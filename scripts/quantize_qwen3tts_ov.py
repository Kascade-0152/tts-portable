# NNCF weight-only quantization of Qwen3-TTS-1.7B-CustomVoice OpenVINO fp16 IR.
# variant: int8 | int4 ; part: metadata | <component name without .xml>
# Components quantized (same set as the 0.6B community int8 reference):
#   openvino_talker_model, openvino_code_predictor_model, openvino_text_embeddings,
#   openvino_talker_embeddings, openvino_code_predictor_embeddings
# codec encoder/decoder + tokenizer/detokenizer stay fp16.
#
# Usage:
#   python quantize_qwen3tts_ov.py int8 metadata    --src <fp16-ov dir> [--dst <int8-ov dir>]
#   python quantize_qwen3tts_ov.py int8 openvino_talker_model --src ... [--dst ...]
#   ... (repeat for each of the 5 components)
import argparse, shutil, time
from pathlib import Path

COMPS = [
    "openvino_talker_model",
    "openvino_code_predictor_model",
    "openvino_text_embeddings",
    "openvino_talker_embeddings",
    "openvino_code_predictor_embeddings",
]


def copy_metadata(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    skip_names = {c + ".bin" for c in COMPS} | {c + ".xml" for c in COMPS}
    for p in src.rglob("*"):
        if p.is_dir():
            continue
        if p.name in skip_names:
            continue
        tgt = dst / p.relative_to(src)
        tgt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, tgt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["int8", "int4"])
    ap.add_argument("part", choices=["metadata"] + COMPS)
    ap.add_argument("--src", default="Qwen3-TTS-1.7B-CustomVoice-fp16-ov")
    ap.add_argument("--dst", default=None)
    args = ap.parse_args()
    src = Path(args.src)
    dst = Path(args.dst) if args.dst else src.with_name(f"Qwen3-TTS-1.7B-CustomVoice-{args.variant}-ov")

    if args.part == "metadata":
        copy_metadata(src, dst)
        print("metadata copied to", dst, flush=True)
        return

    import openvino as ov
    import nncf

    src_xml = src / (args.part + ".xml")
    out_xml = dst / (args.part + ".xml")
    out_xml.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = ov.Core().read_model(str(src_xml))
    print(f"read {args.part} in {time.time()-t0:.0f}s", flush=True)

    if args.variant == "int8":
        mode = nncf.CompressWeightsMode.INT8_ASYM
        kw = dict(group_size=-1)
    else:
        from nncf.quantization.advanced_parameters import AdvancedCompressionParameters
        mode = nncf.CompressWeightsMode.INT4_ASYM
        kw = dict(group_size=128, ratio=1.0,
                  advanced_parameters=AdvancedCompressionParameters(
                      group_size_fallback_mode=nncf.GroupSizeFallbackMode.ADJUST))

    t1 = time.time()
    compressed = nncf.compress_weights(model, mode=mode, **kw)
    print(f"compressed {args.part} ({args.variant}) in {time.time()-t1:.0f}s", flush=True)
    ov.save_model(compressed, str(out_xml), compress_to_fp16=False)
    b = out_xml.with_suffix(".bin").stat().st_size / 1e6
    print(f"saved {out_xml.name} bin={b:.0f}MB total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
