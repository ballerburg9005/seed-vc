import glob
import os
import sys

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("OMP_NUM_THREADS", "4")
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import librosa
import torch
import torchaudio
import yaml

from hf_utils import load_custom_model_from_hf
from modules.commons import build_model, load_checkpoint, recursive_munch, str2bool
from modules.live_audio import (
    AudioPeriods, INPUT_CHANNELS, LiveAudio, block_units_for_realtime, input_peak_label, select_mono_input,
)

device = None
HQ_CHECKPOINT = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth"
V1_PRESETS = {
    "V1 XLSR Tiny · 22.05 kHz": (
        "DiT_uvit_tat_xlsr_ema.pth", "config_dit_mel_seed_uvit_xlsr_tiny.yml", False,
    ),
    "V1 Whisper Small · 22.05 kHz": (
        "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
        "config_dit_mel_seed_uvit_whisper_small_wavenet.yml", False,
    ),
    "V1 Singing · 44.1 kHz": (
        HQ_CHECKPOINT, "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", True,
    ),
}
HQ_PRESET = "V1 Singing · 44.1 kHz"

flag_vc = False

prompt_condition, mel2, style2 = None, None, None
reference_wav_name = ""

prompt_len = 3  # in seconds
prompt_f0_median = None
fp16 = False
@torch.no_grad()
def custom_infer(model_set,
                 reference_wav,
                 new_reference_wav_name,
                 input_wav_res,
                 skip_head,
                 skip_tail,
                 return_length,
                 diffusion_steps,
                 inference_cfg_rate,
                 max_prompt_length,
                 cd_difference=2.0,
                 auto_f0_adjust=False,
                 pitch_shift=0,
                 ):
    # bring in globals so ce_dit_difference etc refer to module-level vars
    global prompt_condition, mel2, style2, reference_wav_name, prompt_len, prompt_f0_median
    # unpack model set, including f0_fn
    (model,
     semantic_fn,
     f0_fn,
     vocoder_fn,
     campplus_model,
     to_mel,
     mel_fn_args,
    ) = model_set
    sr = mel_fn_args["sampling_rate"]
    hop_length = mel_fn_args["hop_size"]
    if prompt_condition is None or reference_wav_name != new_reference_wav_name or prompt_len != max_prompt_length:
        prompt_len = max_prompt_length
        print(f"Setting max prompt length to {max_prompt_length} seconds.")
        reference_wav = reference_wav[:int(sr * prompt_len)]
        reference_wav_tensor = torch.from_numpy(reference_wav).to(device)

        ori_waves_16k = torchaudio.functional.resample(reference_wav_tensor, sr, 16000)
        S_ori = semantic_fn(ori_waves_16k.unsqueeze(0))
        feat2 = torchaudio.compliance.kaldi.fbank(
            ori_waves_16k.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus_model(feat2.unsqueeze(0))

        mel2 = to_mel(reference_wav_tensor.unsqueeze(0))
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)
        prompt_f0 = None
        prompt_f0_median = None
        if f0_fn is not None:
            prompt_f0 = torch.from_numpy(f0_fn(ori_waves_16k, 0.03))[None]
            voiced = prompt_f0[prompt_f0 > 1]
            if voiced.numel():
                prompt_f0_median = voiced.median()
            prompt_f0 = prompt_f0.to(device)
        prompt_condition = model.length_regulator(
            S_ori, ylens=target2_lengths, n_quantizers=3, f0=prompt_f0
        )[0]
        reference_wav_name = new_reference_wav_name

    discarded_frames = round(cd_difference * 50)
    S_alt = semantic_fn(input_wav_res.unsqueeze(0))[:, discarded_frames:]
    total_frames = skip_head + return_length + skip_tail - discarded_frames
    # Round up so the vocoder covers the entire output window plus lookahead.
    mel_frames = (total_frames * sr + 50 * hop_length - 1) // (50 * hop_length)
    target_lengths = torch.tensor([mel_frames], device=S_alt.device)
    cond_f0 = None
    if f0_fn is not None:
        # RMVPE is on a 10 ms grid, while the content encoder uses 20 ms.
        pitch = torch.from_numpy(f0_fn(input_wav_res, 0.03))
        pitch = pitch[2 * discarded_frames:2 * (discarded_frames + total_frames)]
        voiced = pitch > 1
        if auto_f0_adjust and prompt_f0_median is not None and voiced.any():
            pitch[voiced] *= prompt_f0_median / pitch[voiced].median()
        pitch[voiced] *= 2 ** (pitch_shift / 12)
        cond_f0 = pitch.to(device)[None]
    cond = model.length_regulator(
        S_alt, ylens=target_lengths, n_quantizers=3, f0=cond_f0
    )[0]
    cat_condition = torch.cat([prompt_condition, cond], dim=1)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
        vc_target = model.cfm.inference(
            cat_condition,
            torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
            mel2,
            style2,
            None,
            n_timesteps=diffusion_steps,
            inference_cfg_rate=inference_cfg_rate,
            progress=False,
        )
        vc_target = vc_target[:, :, mel2.size(-1) :]
        vc_wave = vocoder_fn(vc_target).flatten()
    output_len = return_length * sr // 50
    tail_len = skip_tail * sr // 50
    end = vc_wave.numel() - tail_len
    return vc_wave[end - output_len:end].float()

def load_models(args):
    global fp16
    fp16 = args.fp16 and device.type == "cuda"
    model_dtype = torch.float16 if fp16 else torch.float32
    f0_condition = getattr(args, "f0_condition", False)
    # load RMVPE for singing side if requested
    if f0_condition:
        from modules.rmvpe import RMVPE
        rmvpe_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
        f0_extractor = RMVPE(rmvpe_path, is_half=False, device=device)
        f0_fn = f0_extractor.infer_from_audio
    else:
        f0_fn = None
    print(f"Using fp16: {fp16}")
    if not args.checkpoint_path or not args.config_path:
        raise ValueError(
            "Please select a .pth checkpoint and a .yml/.yaml config in the GUI."
        )
    dit_checkpoint_path = args.checkpoint_path
    dit_config_path = args.config_path
    config = yaml.safe_load(open(dit_config_path, "r"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = 'DiT'
    model = build_model(model_params, stage="DiT")
    hop_length = config["preprocess_params"]["spect_params"]["hop_length"]
    sr = config["preprocess_params"]["sr"]

    # Load checkpoints
    model, _, _, _ = load_checkpoint(
        model,
        None,
        dit_checkpoint_path,
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )
    for key in model:
        model[key].eval()
        model[key].to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    # Load additional modules
    from modules.campplus.DTDNN import CAMPPlus

    campplus_ckpt_path = load_custom_model_from_hf(
        "funasr/campplus", "campplus_cn_common.bin", config_filename=None
    )
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
    campplus_model.eval()
    campplus_model.to(device)

    vocoder_type = model_params.vocoder.type

    if vocoder_type == 'bigvgan':
        from modules.bigvgan import bigvgan
        bigvgan_name = model_params.vocoder.name
        bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
        # remove weight norm in the model and set to eval mode
        bigvgan_model.remove_weight_norm()
        bigvgan_model = bigvgan_model.eval().to(device)
        vocoder_fn = bigvgan_model
    elif vocoder_type == 'hifigan':
        from modules.hifigan.generator import HiFTGenerator
        from modules.hifigan.f0_predictor import ConvRNNF0Predictor
        hift_config = yaml.safe_load(open('configs/hifigan.yml', 'r'))
        hift_gen = HiFTGenerator(**hift_config['hift'], f0_predictor=ConvRNNF0Predictor(**hift_config['f0_predictor']))
        hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", 'hift.pt', None)
        hift_gen.load_state_dict(torch.load(hift_path, map_location='cpu'))
        hift_gen.eval()
        hift_gen.to(device)
        vocoder_fn = hift_gen
    elif vocoder_type == "vocos":
        vocos_config = yaml.safe_load(open(model_params.vocoder.vocos.config, 'r'))
        vocos_path = model_params.vocoder.vocos.path
        vocos_model_params = recursive_munch(vocos_config['model_params'])
        vocos = build_model(vocos_model_params, stage='mel_vocos')
        vocos_checkpoint_path = vocos_path
        vocos, _, _, _ = load_checkpoint(vocos, None, vocos_checkpoint_path,
                                         load_only_params=True, ignore_modules=[], is_distributed=False)
        _ = [vocos[key].eval().to(device) for key in vocos]
        _ = [vocos[key].to(device) for key in vocos]
        total_params = sum(sum(p.numel() for p in vocos[key].parameters() if p.requires_grad) for key in vocos.keys())
        print(f"Vocoder model total parameters: {total_params / 1_000_000:.2f}M")
        vocoder_fn = vocos.decoder
    else:
        raise ValueError(f"Unknown vocoder type: {vocoder_type}")

    speech_tokenizer_type = model_params.speech_tokenizer.type
    if speech_tokenizer_type == 'whisper':
        # whisper
        from transformers import AutoFeatureExtractor, WhisperModel
        whisper_name = model_params.speech_tokenizer.name
        whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=model_dtype).to(device).eval()
        del whisper_model.decoder
        whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

        def semantic_fn(waves_16k):
            ori_inputs = whisper_feature_extractor([waves_16k.squeeze(0).cpu().numpy()],
                                                   sampling_rate=16000,
                                                   return_tensors="pt",
                                                   return_attention_mask=True)
            ori_input_features = whisper_model._mask_input_features(
                ori_inputs.input_features, attention_mask=ori_inputs.attention_mask).to(device)
            with torch.no_grad():
                ori_outputs = whisper_model.encoder(
                    ori_input_features.to(whisper_model.encoder.dtype),
                    head_mask=None,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
            S_ori = ori_outputs.last_hidden_state.to(torch.float32)
            S_ori = S_ori[:, :waves_16k.size(-1) // 320 + 1]
            return S_ori
    elif speech_tokenizer_type == 'cnhubert':
        from transformers import (
            Wav2Vec2FeatureExtractor,
            HubertModel,
        )
        hubert_model_name = config['model_params']['speech_tokenizer']['name']
        hubert_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(hubert_model_name)
        hubert_model = HubertModel.from_pretrained(hubert_model_name)
        hubert_model = hubert_model.to(device)
        hubert_model = hubert_model.eval()
        hubert_model = hubert_model.to(dtype=model_dtype)

        def semantic_fn(waves_16k):
            ori_waves_16k_input_list = [
                waves_16k[bib].cpu().numpy()
                for bib in range(len(waves_16k))
            ]
            ori_inputs = hubert_feature_extractor(ori_waves_16k_input_list,
                                                  return_tensors="pt",
                                                  return_attention_mask=True,
                                                  padding=True,
                                                  sampling_rate=16000).to(device)
            with torch.no_grad():
                ori_outputs = hubert_model(
                    ori_inputs.input_values.to(dtype=model_dtype),
                )
            S_ori = ori_outputs.last_hidden_state.float()
            return S_ori
    elif speech_tokenizer_type == 'xlsr':
        from transformers import (
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Model,
        )
        model_name = config['model_params']['speech_tokenizer']['name']
        output_layer = config['model_params']['speech_tokenizer']['output_layer']
        wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        wav2vec_model = Wav2Vec2Model.from_pretrained(model_name)
        wav2vec_model.encoder.layers = wav2vec_model.encoder.layers[:output_layer]
        wav2vec_model = wav2vec_model.to(device)
        wav2vec_model = wav2vec_model.eval()
        wav2vec_model = wav2vec_model.to(dtype=model_dtype)

        def semantic_fn(waves_16k):
            ori_waves_16k_input_list = [
                waves_16k[bib].cpu().numpy()
                for bib in range(len(waves_16k))
            ]
            ori_inputs = wav2vec_feature_extractor(ori_waves_16k_input_list,
                                                   return_tensors="pt",
                                                   return_attention_mask=True,
                                                   padding=True,
                                                   sampling_rate=16000).to(device)
            with torch.no_grad():
                ori_outputs = wav2vec_model(
                    ori_inputs.input_values.to(dtype=model_dtype),
                )
            S_ori = ori_outputs.last_hidden_state.float()
            return S_ori
    else:
        raise ValueError(f"Unknown speech tokenizer type: {speech_tokenizer_type}")
    # Generate mel spectrograms
    mel_fn_args = {
        "n_fft": config['preprocess_params']['spect_params']['n_fft'],
        "win_size": config['preprocess_params']['spect_params']['win_length'],
        "hop_size": config['preprocess_params']['spect_params']['hop_length'],
        "num_mels": config['preprocess_params']['spect_params']['n_mels'],
        "sampling_rate": sr,
        "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
        "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
        "center": False
    }
    from modules.audio import mel_spectrogram

    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

    # include f0_fn in tuple for custom_infer
    return (
        model,
        semantic_fn,
        f0_fn,
        vocoder_fn,
        campplus_model,
        to_mel,
        mel_fn_args,
    )

def load_live_v2(config_path, checkpoint_path):
    from hydra.utils import instantiate

    with open(config_path) as config_file:
        config = yaml.safe_load(config_file)
    # The live path only needs the timbre model and its wide content encoder.
    config.update(ar=None, ar_length_regulator=None, content_extractor_narrow=None)
    wrapper = instantiate(config)
    wrapper.load_checkpoints(cfm_checkpoint_path=checkpoint_path, timbre_only=True)
    return wrapper.eval().to(device)


def printt(strr, *args):
    if len(args) == 0:
        print(strr)
    else:
        print(strr % args)

class Config:
    def __init__(self):
        self.device = device


if __name__ == "__main__":
    import argparse
    import json
    import time
    import traceback

    import numpy as np
    import FreeSimpleGUI as sg
    import sounddevice as sd
    import torch.nn.functional as F
    import torchaudio.transforms as tat


    class GUIConfig:
        def __init__(self) -> None:
            self.reference_audio_path: str = ""
            # self.index_path: str = ""
            self.diffusion_steps: int = 10
            self.sr_type: str = "sr_model"
            self.block_time: float = 0.25  # s
            self.threhold: int = -60
            self.crossfade_time: float = 0.05
            self.extra_time_ce: float = 2.5
            self.extra_time: float = 0.5
            self.extra_time_right: float = 2.0
            self.I_noise_reduce: bool = False
            self.O_noise_reduce: bool = False
            self.inference_cfg_rate: float = 0.7
            self.sg_hostapi: str = ""
            self.wasapi_exclusive: bool = False
            self.sg_input_device: str = ""
            self.sg_output_device: str = ""
            # V2 parameters (defaults match the CLI defaults)
            self.v2_intelligibility_cfg_rate: float = 0.7
            self.v2_similarity_cfg_rate: float = 0.7
            # fine controls for singing (F0-conditioned) V1
            self.auto_f0_adjust: bool = True
            self.pitch_shift: int = 0


    class GUI:
        def __init__(self, args) -> None:
            self.gui_config = GUIConfig()
            self.config = Config()
            self.function = "vc"
            self.delay_time = 0
            self.hostapis = None
            self.input_devices = None
            self.output_devices = None
            self.input_devices_indices = None
            self.output_devices_indices = None
            self.stream = None
            self.live_audio = None
            self.infer_time = 0
            self.input_peak = "—"
            self.audio_errors = 0
            self.stream_error = None
            # Keep args around & discover available checkpoints/configs
            self.args = args
            # build lists of all .pth under ./checkpoints and .yml/.yaml under ./configs
            os.makedirs("checkpoints", exist_ok=True)
            self.checkpoint_list = sorted(
                os.path.join("checkpoints", f)
                for f in os.listdir("checkpoints") if f.endswith(".pth")
            )
            self.config_list = sorted(
                os.path.join(root, f)
                for root, _, files in os.walk("configs")
                for f in files if f.endswith((".yaml", ".yml"))
            )
            # discover all vc_wrapper YAMLs under configs/v2
            self.v2_config_list = sorted(
                glob.glob(os.path.join("configs","v2","*.yml")) +
                glob.glob(os.path.join("configs","v2","*.yaml"))
            )
            # do not auto-load at startup; user must click "Load Model"
            self.model_set = None
            self.v2_wrapper = None
            self.use_v2 = False
            self.update_devices()
            self.launcher()

        @property
        def settings_path(self):
            name = "live-hq.json" if self.args.hq else "config.json"
            return os.path.join("configs", "inuse", name)

        def load(self):
            os.makedirs("configs/inuse", exist_ok=True)
            data = {
                "sr_type": "sr_device" if self.args.hq else "sr_model",
                "block_time": 0.5 if self.args.hq else 0.3,
                "auto_fit_block": True,
                "crossfade_length": 0.04,
                "extra_time_ce": 2.5,
                "extra_time": 0.5,
                "extra_time_right": 0.04,
                "diffusion_steps": 12 if self.args.hq else 10,
                "inference_cfg_rate": 0.7,
                "max_prompt_length": 3.0,
            }
            try:
                with open(self.settings_path) as settings:
                    data.update(json.load(settings))
            except (OSError, ValueError):
                pass
            hostapi = data.get("sg_hostapi")
            if hostapi not in self.hostapis:
                hostapi = self.hostapis[0]
            self.update_devices(hostapi_name=hostapi)
            data["sg_hostapi"] = hostapi
            for key, names, indices, default in (
                ("sg_input_device", self.input_devices, self.input_devices_indices, sd.default.device[0]),
                ("sg_output_device", self.output_devices, self.output_devices_indices, sd.default.device[1]),
            ):
                if data.get(key) not in names:
                    index = indices.index(default) if default in indices else 0
                    data[key] = names[index] if names else ""
            if data.get("input_channel") not in INPUT_CHANNELS:
                data["input_channel"] = INPUT_CHANNELS[0]
            data["sr_model"] = data["sr_type"] == "sr_model"
            data["sr_device"] = not data["sr_model"]
            return data

        def launcher(self):
            self.config = Config()
            data = self.load()
            sg.theme("LightBlue3")
            layout = [
                # --- MODEL TYPE RADIO ---
                [
                    sg.Radio("Use V1 model", "model_type", key="use_v1", default=True, enable_events=True),
                    sg.Radio("V2 timbre conversion", "model_type", key="use_v2", default=False, enable_events=True),
                ],

                # --- V1 Model Selection (only meaningful if use_v1) ---
                [
                    sg.pin(sg.Frame(
                        title="V1 Model Selection", key="v1_model_frame",
                        layout=[
                            [
                                sg.Text("Preset"),
                                sg.Combo(
                                    ["Custom", *V1_PRESETS],
                                    default_value=(
                                        HQ_PRESET if self.args.hq and not self.args.checkpoint_path
                                        else "Custom" if self.args.checkpoint_path
                                        else next(iter(V1_PRESETS))
                                    ),
                                    key="v1_preset",
                                    readonly=True,
                                    size=(32, 1),
                                ),
                            ],
                            [
                                sg.Text("Checkpoint (.pth):"),
                                sg.Combo(
                                    self.checkpoint_list,
                                    key="checkpoint_dropdown",
                                    default_value=self.args.checkpoint_path or "",
                                    size=(50, 1),
                                ),
                            ],
                            [
                                sg.Text("Config (.yml/.yaml):"),
                                sg.Combo(
                                    self.config_list,
                                    key="config_dropdown",
                                    default_value=self.args.config_path or "",
                                    size=(50, 1),
                                ),
                            ],
                            [
                                sg.Checkbox(
                                    "Use F0 conditioning for custom model",
                                    key="f0_condition",
                                    default=self.args.hq
                                ),
                            ],
                            [
                                sg.Checkbox(
                                    "Auto F0 adjust",
                                    key="auto_f0_adjust",
                                    default=not self.args.hq,
                                    tooltip="Roughly match pitch level to reference when F0-conditioned"
                                ),
                            ],
                            [
                                sg.Text("Pitch shift (semitones)"),
                                sg.Slider(
                                    range=(-24, 24),
                                    default_value=0,
                                    resolution=1,
                                    orientation="h",
                                    size=(40,15),
                                    key="pitch_shift",
                                    enable_events=True,
                                    tooltip="Semitone shift applied after F0 adjust"
                                ),
                            ],
                        ],
                    ))
                ],

                # --- V2 Model Selection (only meaningful if use_v2) ---
                [
                    sg.pin(sg.Frame(
                        title="V2 Model Selection",
                        layout=[
                            [
                                sg.Text("CFM checkpoint (.pth):"),
                                sg.Input(key="cfm_checkpoint_path", size=(45,1)),
                                sg.FileBrowse(target="cfm_checkpoint_path", file_types=[("PTH Files", "*.pth")]),
                            ],
                            [
                                sg.Text("Wrapper config:"),
                                sg.Combo(
                                    self.v2_config_list,
                                    key="v2_wrapper_config",
                                    default_value=self.v2_config_list[0] if self.v2_config_list else "",
                                    size=(50,1),
                                ),
                            ],
                        ],
                        key="v2_model_frame",
                        visible=False
                    ))
                ],

                # --- V2 Inference Parameters ---
                [
                    sg.pin(sg.Frame(
                        title="V2 Parameters",
                        layout=[
                            [sg.Text("Intelligibility CFG rate:"), sg.Slider(range=(0.0,1.0), default_value=0.7, resolution=0.1, orientation="h", key="v2_intelligibility_cfg_rate", enable_events=True)],
                            [sg.Text("Similarity CFG rate:"), sg.Slider(range=(0.0,1.0), default_value=0.7, resolution=0.1, orientation="h", key="v2_similarity_cfg_rate", enable_events=True)],
                        ],
                        key="v2_params_frame",
                        visible=False
                    ))
                ],

                # --- Load reference audio ---
                [
                    sg.Frame(
                        title="Load reference audio",
                        layout=[
                            [
                                sg.Input(
                                    default_text=data.get("reference_audio_path", ""),
                                    key="reference_audio_path",
                                ),
                                sg.FileBrowse(
                                    "choose an audio file",
                                    initial_folder=os.path.join(
                                        os.getcwd(), "examples/reference"
                                    ),
                                    file_types=[
                                        ("WAV Files", "*.wav"),
                                        ("MP3 Files", "*.mp3"),
                                        ("FLAC Files", "*.flac"),
                                        ("M4A Files", "*.m4a"),
                                        ("OGG Files", "*.ogg"),
                                        ("Opus Files", "*.opus"),
                                    ],
                                ),
                            ],
                        ],
                    )
                ],

                # --- Sound Device ---
                [
                    sg.Frame(
                        layout=[
                            [
                                sg.Text("Device type"),
                                sg.Combo(
                                    self.hostapis,
                                    key="sg_hostapi",
                                    default_value=data.get("sg_hostapi", ""),
                                    enable_events=True,
                                    size=(20, 1),
                                ),
                                sg.Checkbox(
                                    "WASAPI Exclusive Device",
                                    key="sg_wasapi_exclusive",
                                    default=data.get("sg_wasapi_exclusive", False),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Input Device"),
                                sg.Combo(
                                    self.input_devices,
                                    key="sg_input_device",
                                    default_value=data.get("sg_input_device", ""),
                                    enable_events=True,
                                    size=(45, 1),
                                ),
                            ],
                            [
                                sg.Text("Mic channel"),
                                sg.Combo(
                                    INPUT_CHANNELS, key="input_channel", readonly=True, enable_events=True,
                                    default_value=data["input_channel"], size=(8, 1),
                                ),
                                sg.Text("Input peak (L / R → selected)"),
                                sg.Text("—", key="input_peak", size=(24, 1)),
                            ],
                            [
                                sg.Text("Output Device"),
                                sg.Combo(
                                    self.output_devices,
                                    key="sg_output_device",
                                    default_value=data.get("sg_output_device", ""),
                                    enable_events=True,
                                    size=(45, 1),
                                ),
                            ],
                            [
                                sg.Button("Reload devices", key="reload_devices"),
                                sg.Radio(
                                    "Use model sampling rate",
                                    "sr_type",
                                    key="sr_model",
                                    default=data.get("sr_model", True),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "Use device sampling rate",
                                    "sr_type",
                                    key="sr_device",
                                    default=data.get("sr_device", False),
                                    enable_events=True,
                                ),
                                sg.Text("Sampling rate:"),
                                sg.Text("", key="sr_stream"),
                            ],
                        ],
                        title="Sound Device",
                    )
                ],

                # --- Regular settings ---
                [
                    sg.Frame(
                        layout=[
                            [
                                sg.Text("Diffusion steps"),
                                sg.Slider(
                                    range=(1, 30),
                                    key="diffusion_steps",
                                    resolution=1,
                                    orientation="h",
                                    default_value=data.get("diffusion_steps", 10),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Inference cfg rate"),
                                sg.Slider(
                                    range=(0.0, 1.0),
                                    key="inference_cfg_rate",
                                    resolution=0.1,
                                    orientation="h",
                                    default_value=data.get("inference_cfg_rate", 0.7),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Max prompt length (s)"),
                                sg.Slider(
                                    range=(1.0, 20.0),
                                    key="max_prompt_length",
                                    resolution=0.5,
                                    orientation="h",
                                    default_value=data.get("max_prompt_length", 3.0),
                                    enable_events=True,
                                ),
                            ],
                        ],
                        title="Regular settings",
                    ),
                    sg.Frame(
                        layout=[
                            [
                                sg.Text("Block time"),
                                sg.Slider(
                                    range=(0.04, 3.0),
                                    key="block_time",
                                    resolution=0.02,
                                    orientation="h",
                                    default_value=data.get("block_time", 1.0),
                                    enable_events=True,
                                ),
                                sg.Checkbox(
                                    "Fit block to inference speed", key="auto_fit_block",
                                    default=data["auto_fit_block"],
                                    tooltip="Benchmark at startup and grow the block when the model needs more time.",
                                ),
                            ],
                            [
                                sg.Text("Crossfade length"),
                                sg.Slider(
                                    range=(0.02, 0.5),
                                    key="crossfade_length",
                                    resolution=0.02,
                                    orientation="h",
                                    default_value=data.get("crossfade_length", 0.1),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Extra content encoder context time (left)"),
                                sg.Slider(
                                    range=(0.5, 10.0),
                                    key="extra_time_ce",
                                    resolution=0.1,
                                    orientation="h",
                                    default_value=data.get("extra_time_ce", 5.0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Extra DiT context time (left)"),
                                sg.Slider(
                                    range=(0.5, 10.0),
                                    key="extra_time",
                                    resolution=0.1,
                                    orientation="h",
                                    default_value=data.get("extra_time", 5.0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Extra context time (right)"),
                                sg.Slider(
                                    range=(0.02, 10.0),
                                    key="extra_time_right",
                                    resolution=0.02,
                                    orientation="h",
                                    default_value=data.get("extra_time_right", 2.0),
                                    enable_events=True,
                                ),
                            ],
                        ],
                        title="Performance settings",
                    ),
                ],

                # --- Start/Stop and function selection ---
                [
                    sg.Button("Load Model", key="load_model"),
                    sg.Button("Start Audio", key="start_vc"),
                    sg.Button("Stop Audio", key="stop_vc"),
                    sg.Radio(
                        "Input listening",
                        "function",
                        key="im",
                        default=False,
                        enable_events=True,
                    ),
                    sg.Radio(
                        "Voice Conversion",
                        "function",
                        key="vc",
                        default=True,
                        enable_events=True,
                    ),
                    sg.Text("Compute device"),
                    sg.Text("—", key="compute_device"),
                ],
                [
                    sg.Text("Estimated delay (ms):"),
                    sg.Text("0", key="delay_time"),
                    sg.Text("Processing / block (ms):"),
                    sg.Text("0", key="infer_time"),
                    sg.Text("Audio overruns:"),
                    sg.Text("0", key="audio_errors"),
                    sg.Text("Missed blocks:"),
                    sg.Text("0", key="missed_blocks"),
                ],
            ]
            main_col = sg.Column(layout, key="main_col", scrollable=True, vertical_scroll_only=True, expand_x=True, expand_y=True)
            screen_width, screen_height = sg.Window.get_screen_size()
            size = (min(980, screen_width - 50), min(900, screen_height - 100))
            self.window = sg.Window("Seed-VC Live", [[main_col]], size=size, finalize=True, resizable=True)
            self.event_handler()

        def event_handler(self):
            global flag_vc
            while True:
                event, values = self.window.read(timeout=200)
                worker_error = self.live_audio.error if self.live_audio is not None else None
                if self.stream_error or worker_error is not None:
                    error = self.stream_error or f"Audio processing failed: {worker_error}"
                    self.stream_error = None
                    self.stop_stream()
                    sg.popup_error(error)
                if event == sg.TIMEOUT_EVENT:
                    if flag_vc:
                        self.window["infer_time"].update(
                            f"{self.infer_time} / {1000 * self.block_frame / self.gui_config.samplerate:.0f}"
                        )
                        self.window["input_peak"].update(self.input_peak)
                        self.window["audio_errors"].update(self.audio_errors)
                        self.window["missed_blocks"].update(self.live_audio.missed_blocks)
                    continue
                if event == sg.WINDOW_CLOSED:
                    self.stop_stream()
                    exit()

                # track which model type was selected
                if event in ["use_v1", "use_v2"]:
                    self.stop_stream()
                    self.use_v2 = values.get("use_v2", False)
                    self.window["v2_model_frame"].update(visible=self.use_v2)
                    self.window["v2_params_frame"].update(visible=self.use_v2)
                    self.window["v1_model_frame"].update(visible=not self.use_v2)
                    self.window["main_col"].contents_changed()
                    continue

                # --- LOAD MODEL BUTTON HANDLER ---
                if event == "load_model":
                    self.stop_stream()
                    global prompt_condition, mel2, style2, reference_wav_name
                    prompt_condition = mel2 = style2 = None
                    reference_wav_name = ""
                    self.use_v2 = values["use_v2"]
                    self.model_set = self.v2_wrapper = None
                    self.gui_config.auto_f0_adjust = values["auto_f0_adjust"]
                    self.gui_config.pitch_shift = int(values["pitch_shift"])
                    try:
                        if self.use_v2:
                            self.v2_wrapper = load_live_v2(
                                values["v2_wrapper_config"],
                                values["cfm_checkpoint_path"].strip() or None,
                            )
                        else:
                            load_args = argparse.Namespace(**vars(self.args))
                            preset = V1_PRESETS.get(values["v1_preset"])
                            if preset:
                                checkpoint, config, load_args.f0_condition = preset
                                load_args.checkpoint_path = load_custom_model_from_hf("Plachta/Seed-VC", checkpoint)
                                load_args.config_path = os.path.join("configs", "presets", config)
                            else:
                                load_args.checkpoint_path = values["checkpoint_dropdown"]
                                load_args.config_path = values["config_dropdown"]
                                load_args.f0_condition = values["f0_condition"]
                            self.model_set = load_models(load_args)
                    except Exception as exc:
                        traceback.print_exc()
                        sg.popup_error(f"Model load failed: {exc}")
                        continue
                    sg.popup("Model loaded")
                    continue

                if event == "reload_devices" or event == "sg_hostapi":
                    self.stop_stream()
                    self.gui_config.sg_hostapi = values["sg_hostapi"]
                    self.update_devices(hostapi_name=values["sg_hostapi"])
                    if self.gui_config.sg_hostapi not in self.hostapis:
                        self.gui_config.sg_hostapi = self.hostapis[0]
                    self.window["sg_hostapi"].Update(values=self.hostapis)
                    self.window["sg_hostapi"].Update(value=self.gui_config.sg_hostapi)
                    if (
                        self.gui_config.sg_input_device not in self.input_devices
                        and len(self.input_devices) > 0
                    ):
                        self.gui_config.sg_input_device = self.input_devices[0]
                    self.window["sg_input_device"].Update(values=self.input_devices)
                    self.window["sg_input_device"].Update(
                        value=self.gui_config.sg_input_device
                    )
                    if self.gui_config.sg_output_device not in self.output_devices:
                        self.gui_config.sg_output_device = next(iter(self.output_devices), "")
                    self.window["sg_output_device"].Update(values=self.output_devices)
                    self.window["sg_output_device"].Update(
                        value=self.gui_config.sg_output_device
                    )
                if event == "start_vc" and not flag_vc:
                    try:
                        if not self.set_values(values):
                            continue
                        if self.function == "vc":
                            self.window["compute_device"].update(self.compute_device_name())
                            self.window["infer_time"].update("Testing…")
                            self.window.refresh()
                        self.start_vc()
                    except Exception as exc:
                        self.stop_stream()
                        traceback.print_exc()
                        self.window["infer_time"].update("—")
                        sg.popup_error(f"Could not start audio: {exc}")
                        continue
                    if self.stream is not None:
                        settings = {
                            "reference_audio_path": values["reference_audio_path"],
                            # "index_path": values["index_path"],
                            "sg_hostapi": values["sg_hostapi"],
                            "sg_wasapi_exclusive": values["sg_wasapi_exclusive"],
                            "sg_input_device": values["sg_input_device"],
                            "input_channel": values["input_channel"],
                            "sg_output_device": values["sg_output_device"],
                            "sr_type": ["sr_model", "sr_device"][
                                [
                                    values["sr_model"],
                                    values["sr_device"],
                                ].index(True)
                            ],
                            # "threhold": values["threhold"],
                            "diffusion_steps": values["diffusion_steps"],
                            "inference_cfg_rate": values["inference_cfg_rate"],
                            "max_prompt_length": values["max_prompt_length"],
                            "block_time": values["block_time"],
                            "auto_fit_block": values["auto_fit_block"],
                            "crossfade_length": values["crossfade_length"],
                            "extra_time_ce": values["extra_time_ce"],
                            "extra_time": values["extra_time"],
                            "extra_time_right": values["extra_time_right"],
                        }
                        with open(self.settings_path, "w") as j:
                            json.dump(settings, j)
                        self.delay_time = (
                            sum(self.stream.latency)
                            + (
                                (1 + self.live_audio.delay_blocks) * self.block_frame
                                + self.conversion_context_frames
                            ) / self.gui_config.samplerate
                        )
                        device_rate = self.gui_config.samplerate
                        rate_label = (
                            f"{device_rate} Hz" if self.function == "im"
                            else f"{self.model_sample_rate} → {device_rate} Hz"
                        )
                        self.window["sr_stream"].update(rate_label)
                        if self.function == "im":
                            self.window["compute_device"].update("Input listening")
                        elif self.gui_config.auto_fit_block:
                            self.window["block_time"].update(self.block_frame / device_rate)
                        self.window["delay_time"].update(
                            int(np.round(self.delay_time * 1000))
                        )
                elif event == "diffusion_steps":
                    self.gui_config.diffusion_steps = values["diffusion_steps"]
                elif event == "inference_cfg_rate":
                    self.gui_config.inference_cfg_rate = values["inference_cfg_rate"]
                elif event == "input_channel":
                    self.input_channel = values["input_channel"]
                elif event in ["vc", "im"]:
                    if event != self.function:
                        self.stop_stream()
                        self.function = event
                elif event == "pitch_shift":
                    # update pitch shift value when slider moves
                    self.gui_config.pitch_shift = int(values["pitch_shift"])
                elif event == "stop_vc":
                    # Stop streaming on stop button
                    self.stop_stream()

        def set_values(self, values):
            self.function = "im" if values["im"] else "vc"
            if self.function == "vc":
                if len(values["reference_audio_path"].strip()) == 0:
                    sg.popup("Choose an audio file")
                    return False
                if (self.v2_wrapper if self.use_v2 else self.model_set) is None:
                    sg.popup("Load the model before starting voice conversion.")
                    return False
                if values["extra_time"] > values["extra_time_ce"]:
                    sg.popup("DiT left context must be at most the content encoder left context.")
                    return False
            if values["sg_input_device"] not in self.input_devices or values["sg_output_device"] not in self.output_devices:
                sg.popup("Select an available input and output device.")
                return False
            self.set_devices(values["sg_input_device"], values["sg_output_device"])
            self.input_channel = values["input_channel"]
            self.gui_config.sg_hostapi = values["sg_hostapi"]
            self.gui_config.sg_wasapi_exclusive = values["sg_wasapi_exclusive"]
            self.gui_config.sg_input_device = values["sg_input_device"]
            self.gui_config.sg_output_device = values["sg_output_device"]
            self.gui_config.reference_audio_path = values["reference_audio_path"]
            self.gui_config.sr_type = ["sr_model", "sr_device"][
                [
                    values["sr_model"],
                    values["sr_device"],
                ].index(True)
            ]
            self.gui_config.diffusion_steps = values["diffusion_steps"]
            self.gui_config.v2_intelligibility_cfg_rate = values["v2_intelligibility_cfg_rate"]
            self.gui_config.v2_similarity_cfg_rate = values["v2_similarity_cfg_rate"]
            self.gui_config.inference_cfg_rate = values["inference_cfg_rate"]
            self.gui_config.max_prompt_length = values["max_prompt_length"]
            self.gui_config.block_time = values["block_time"]
            self.gui_config.auto_fit_block = values["auto_fit_block"]
            self.gui_config.crossfade_time = values["crossfade_length"]
            self.gui_config.extra_time_ce = values["extra_time_ce"]
            self.gui_config.extra_time = values["extra_time"]
            self.gui_config.extra_time_right = values["extra_time_right"]
            return True

        def compute_device_name(self):
            if device.type == "cuda":
                return f"CUDA · {torch.cuda.get_device_name(device)}"
            return device.type.upper()

        def start_vc(self):
            self.input_channels, self.output_channels = self.get_device_channels()
            self.active_input_channel = None
            if self.function == "im":
                self.gui_config.samplerate = self.get_device_samplerate()
                self.device_period = round(self.gui_config.samplerate / 50)
                self.block_frame = 2 * self.device_period
                self.conversion_context_frames = 0
                self.start_stream()
                return

            if device.type == "mps":
                torch.mps.empty_cache()
            else:
                torch.cuda.empty_cache()
            model_sr = self.v2_wrapper.sr if self.use_v2 else self.model_set[-1]["sampling_rate"]
            self.model_sample_rate = model_sr
            self.reference_wav, _ = librosa.load(
                self.gui_config.reference_audio_path,
                sr=model_sr,
                duration=self.gui_config.max_prompt_length,
            )
            if self.reference_wav.size < model_sr // 4:
                raise ValueError("Choose a reference at least 0.25 seconds long.")
            self.gui_config.samplerate = (
                model_sr if self.gui_config.sr_type == "sr_model" else self.get_device_samplerate()
            )
            if self.gui_config.samplerate % 50:
                raise ValueError("Choose an audio sample rate divisible by 50 Hz.")
            self.zc = self.gui_config.samplerate // 50  # 20 ms
            self.device_period = self.zc
            self.resampler = tat.Resample(
                orig_freq=self.gui_config.samplerate,
                new_freq=16000,
                dtype=torch.float32,
            ).to(self.config.device)
            self.resampler2 = None
            if model_sr != self.gui_config.samplerate:
                self.resampler2 = tat.Resample(model_sr, self.gui_config.samplerate).to(device)
            if self.use_v2:
                self.v2_prompt = self.v2_wrapper.prepare_live_prompt(
                    torch.from_numpy(self.reference_wav).to(device)[None]
                )
            else:
                # Reload conditioning when starting again, including edited reference files.
                global prompt_condition
                prompt_condition = None
            units = round(self.gui_config.block_time * 50)
            if self.gui_config.auto_fit_block:
                self.fit_conversion_block(units)
            else:
                self.prepare_conversion_buffers(units)
                self.render_block()
            self.start_stream()

        def fit_conversion_block(self, units):
            sample = librosa.resample(
                self.reference_wav, orig_sr=self.model_sample_rate, target_sr=self.gui_config.samplerate
            )
            for _ in range(4):
                self.prepare_conversion_buffers(units)
                length = self.block_frame
                capture = np.resize(sample, length)[:, None]
                playback = np.empty((length, self.output_channels), dtype=np.float32)
                # Build prompt conditioning and initialize kernels before measuring.
                self.process_audio(capture, playback, True)
                peak_ms = 0
                for _ in range(2):
                    self.process_audio(capture, playback, False)
                    peak_ms = max(peak_ms, self.infer_time)
                print(f"{self.compute_device_name()}: {peak_ms} ms processing / {units * 20} ms block")
                required = block_units_for_realtime(peak_ms)
                if required <= units:
                    # Open the microphone with empty input history and a warm model.
                    self.prepare_conversion_buffers(units)
                    return
                if required > 150:
                    break
                units = required

            raise RuntimeError(
                f"{self.compute_device_name()} needs more time per block. "
                f"Last measured inference: {peak_ms} ms. "
                "Try fewer diffusion steps, lower CFG, or the XLSR Tiny preset."
            )

        def prepare_conversion_buffers(self, units):
            self.block_frame = units * self.zc
            self.block_frame_16k = units * 320
            self.crossfade_frame = (
                int(
                    np.round(
                        self.gui_config.crossfade_time
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.sola_buffer_frame = self.crossfade_frame
            self.sola_search_frame = self.zc
            self.extra_frame = (
                int(
                    np.round(
                        self.gui_config.extra_time_ce
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.extra_frame_right = (
                    int(
                        np.round(
                            self.gui_config.extra_time_right
                            * self.gui_config.samplerate
                            / self.zc
                        )
                    )
                    * self.zc
            )
            self.conversion_context_frames = (
                self.crossfade_frame + self.sola_search_frame + self.extra_frame_right
            )
            self.input_wav: torch.Tensor = torch.zeros(
                self.extra_frame + self.block_frame + self.conversion_context_frames,
                device=self.config.device,
                dtype=torch.float32,
            )  # 2 * 44100 + 0.08 * 44100 + 0.01 * 44100 + 0.25 * 44100
            self.input_wav_res: torch.Tensor = torch.zeros(
                320 * self.input_wav.shape[0] // self.zc,
                device=self.config.device,
                dtype=torch.float32,
            )  # input wave 44100 -> 16000
            self.sola_buffer: torch.Tensor = torch.zeros(
                self.sola_buffer_frame, device=self.config.device, dtype=torch.float32
            )
            self.skip_head = self.extra_frame // self.zc
            self.skip_tail = self.extra_frame_right // self.zc
            self.return_length = (
                self.block_frame + self.sola_buffer_frame + self.sola_search_frame
            ) // self.zc
            self.fade_in_window: torch.Tensor = (
                torch.sin(
                    0.5
                    * np.pi
                    * torch.linspace(
                        0.0,
                        1.0,
                        steps=self.sola_buffer_frame,
                        device=self.config.device,
                        dtype=torch.float32,
                    )
                )
                ** 2
            )
            self.fade_out_window: torch.Tensor = 1 - self.fade_in_window

        def start_stream(self):
            global flag_vc
            if not flag_vc:
                if (
                    "WASAPI" in self.gui_config.sg_hostapi
                    and self.gui_config.sg_wasapi_exclusive
                ):
                    extra_settings = sd.WasapiSettings(exclusive=True)
                else:
                    extra_settings = None
                self.audio_errors = 0
                self.infer_time = 0
                self.input_peak = "—"
                self.live_audio = LiveAudio(
                    self.process_audio, self.block_frame, self.output_channels, self.gui_config.samplerate
                )
                self.audio_periods = AudioPeriods(self.live_audio, self.device_period, self.input_channels)
                self.live_audio.start()
                self.stream = sd.Stream(
                    callback=self.audio_callback,
                    blocksize=self.device_period,
                    samplerate=self.gui_config.samplerate,
                    channels=(self.input_channels, self.output_channels),
                    dtype="float32",
                    extra_settings=extra_settings,
                )
                self.stream.start()
                flag_vc = True

        def stop_stream(self):
            global flag_vc
            flag_vc = False
            try:
                if self.stream is not None:
                    try:
                        self.stream.abort(ignore_errors=True)
                    finally:
                        self.stream.close(ignore_errors=True)
                        self.stream = None
            finally:
                if self.live_audio is not None:
                    self.live_audio.close()
                    self.live_audio = None

        @torch.no_grad()
        def render_block(self):
            if self.use_v2:
                wav = self.v2_wrapper.convert_live_timbre(
                    self.input_wav_res[None],
                    self.v2_prompt,
                    round((self.gui_config.extra_time_ce - self.gui_config.extra_time) * 50),
                    self.return_length,
                    self.skip_tail,
                    int(self.gui_config.diffusion_steps),
                    [self.gui_config.v2_intelligibility_cfg_rate, self.gui_config.v2_similarity_cfg_rate],
                )
            else:
                wav = custom_infer(
                    self.model_set,
                    self.reference_wav,
                    self.gui_config.reference_audio_path,
                    self.input_wav_res,
                    self.skip_head,
                    self.skip_tail,
                    self.return_length,
                    int(self.gui_config.diffusion_steps),
                    self.gui_config.inference_cfg_rate,
                    self.gui_config.max_prompt_length,
                    self.gui_config.extra_time_ce - self.gui_config.extra_time,
                    auto_f0_adjust=self.gui_config.auto_f0_adjust,
                    pitch_shift=self.gui_config.pitch_shift,
                )
            if self.resampler2 is not None:
                wav = self.resampler2(wav)
            return wav

        def audio_callback(self, indata, outdata, frames, times, status):
            if status.input_overflow or status.output_underflow:
                self.audio_errors += 1
            try:
                self.audio_periods.exchange(indata, outdata, status.input_overflow)
            except Exception as exc:
                outdata.fill(0)
                self.stream_error = f"Audio processing failed: {exc}"
                traceback.print_exc()
                raise sd.CallbackAbort from exc

        @torch.no_grad()
        def process_audio(self, indata, outdata, discontinuity):
            start_time = time.perf_counter()
            channel = self.input_channel
            mono = select_mono_input(indata, channel)
            self.input_peak = input_peak_label(indata, mono)
            if self.function == "im":
                outdata[:] = mono[:, None]
                self.infer_time = round((time.perf_counter() - start_time) * 1000)
                return
            if discontinuity or channel != self.active_input_channel:
                self.input_wav.zero_()
                self.input_wav_res.zero_()
                self.sola_buffer.zero_()
                self.active_input_channel = channel
            indata = mono
            self.input_wav[: -self.block_frame] = self.input_wav[
                self.block_frame :
            ].clone()
            self.input_wav[-indata.shape[0] :] = torch.from_numpy(indata).to(
                self.config.device
            )
            self.input_wav_res[: -self.block_frame_16k] = self.input_wav_res[
                self.block_frame_16k :
            ].clone()
            # Resample with a block of history to keep the filter continuous.
            resampled = self.resampler(self.input_wav[-self.block_frame - 2 * self.zc:])
            resampled_length = self.block_frame_16k + 320
            self.input_wav_res[-resampled_length:] = resampled[-resampled_length:]
            infer_wav = self.render_block()

            # --- SOLA algorithm from https://github.com/yxlllc/DDSP-SVC ---
            # Reserve room for the full playback block, overlap, and alignment search.
            min_len = self.block_frame + self.sola_buffer_frame + self.sola_search_frame
            if infer_wav.shape[0] < min_len:
                pad = torch.zeros(
                    min_len - infer_wav.shape[0],
                    device=infer_wav.device,
                    dtype=infer_wav.dtype,
                )
                infer_wav = torch.cat([infer_wav, pad], dim=0)

            conv_input = infer_wav[
                None, None, : self.sola_buffer_frame + self.sola_search_frame
            ]
            # Make sure input & window are the same dtype (avoid Half vs Float mismatch)
            if conv_input.dtype != self.sola_buffer.dtype:
                conv_input = conv_input.to(self.sola_buffer.dtype)

            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
            cor_den = torch.sqrt(
                F.conv1d(
                    conv_input**2,
                    torch.ones(1, 1, self.sola_buffer_frame, device=self.config.device),
                )
                + 1e-8
            )

            tensor = cor_nom[0, 0] / cor_den[0, 0]
            sola_offset = torch.argmax(tensor).item()

            infer_wav = infer_wav[sola_offset:]
            infer_wav[: self.sola_buffer_frame] *= self.fade_in_window
            infer_wav[: self.sola_buffer_frame] += (
                self.sola_buffer * self.fade_out_window
            )
            self.sola_buffer[:] = infer_wav[
                self.block_frame : self.block_frame + self.sola_buffer_frame
            ]
            outdata[:] = (
                infer_wav[: self.block_frame]
                .repeat(self.output_channels, 1)
                .t()
                .cpu()
                .numpy()
            )

            self.infer_time = round((time.perf_counter() - start_time) * 1000)

        def update_devices(self, hostapi_name=None):
            """Get input and output devices."""
            global flag_vc
            flag_vc = False
            sd._terminate()
            sd._initialize()
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
            for hostapi in hostapis:
                for device_idx in hostapi["devices"]:
                    devices[device_idx]["hostapi_name"] = hostapi["name"]
            self.hostapis = [hostapi["name"] for hostapi in hostapis]
            if hostapi_name not in self.hostapis:
                hostapi_name = self.hostapis[0]
            self.input_devices = [
                d["name"]
                for d in devices
                if d["max_input_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]
            self.output_devices = [
                d["name"]
                for d in devices
                if d["max_output_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]
            self.input_devices_indices = [
                d["index"] if "index" in d else d["name"]
                for d in devices
                if d["max_input_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]
            self.output_devices_indices = [
                d["index"] if "index" in d else d["name"]
                for d in devices
                if d["max_output_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]

        def set_devices(self, input_device, output_device):
            """set input and output devices."""
            sd.default.device[0] = self.input_devices_indices[
                self.input_devices.index(input_device)
            ]
            sd.default.device[1] = self.output_devices_indices[
                self.output_devices.index(output_device)
            ]
            printt("Input device: %s:%s", str(sd.default.device[0]), input_device)
            printt("Output device: %s:%s", str(sd.default.device[1]), output_device)

        def get_device_samplerate(self):
            return int(
                sd.query_devices(device=sd.default.device[0])["default_samplerate"]
            )

        def get_device_channels(self):
            max_input_channels = sd.query_devices(device=sd.default.device[0])[
                "max_input_channels"
            ]
            max_output_channels = sd.query_devices(device=sd.default.device[1])[
                "max_output_channels"
            ]
            return min(max_input_channels, 2), min(max_output_channels, 2)


    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Path to the model checkpoint")
    parser.add_argument("--config-path", type=str, default=None, help="Path to the vocoder checkpoint")
    parser.add_argument("--fp16", type=str2bool, nargs="?", const=True, help="Whether to use fp16", default=True)
    parser.add_argument("--gpu", type=int, help="Which GPU id to use", default=0)
    parser.add_argument("--hq", action="store_true", help="Preselect the V1 44.1 kHz singing model")
    args = parser.parse_args()

    cuda_target = f"cuda:{args.gpu}"

    if torch.cuda.is_available():
        device = torch.device(cuda_target)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    gui = GUI(args)
