"""Load Cohere once per worker and transcribe local audio files."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def load_audio(audio_path: Path) -> np.ndarray:
    pcm = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(audio_path.resolve(strict=True)),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
        timeout=120,
    ).stdout
    if not pcm:
        raise ValueError("No audio samples decoded")
    samples = np.frombuffer(pcm, dtype="<f4").copy()
    return samples


class CohereTranscriber:
    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                use_kernels=False,
            )
            .eval()
            .to(device)
        )

    def transcribe(self, audio_path: Path, *, timestamps: bool = False) -> dict:
        return self.transcribe_samples(load_audio(audio_path), timestamps=timestamps)

    def transcribe_samples(self, samples: np.ndarray, *, timestamps: bool = False) -> dict:
        with torch.inference_mode():
            inputs = self.processor.apply_transcription_request(
                samples, language="vi", transcript_mode="verbatim"
            ).to(self.device, dtype=torch.bfloat16)
            decoded = (
                self.model.generate(**inputs, return_alignment_logits=True)
                if timestamps
                else self.model.generate(**inputs)
            )
            sequences = decoded.sequences if timestamps else decoded
            chunk_index = inputs["audio_chunk_index"]
            text = self.processor.decode(
                sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
            )[0]
            result = {"text": text, "duration_seconds": len(samples) / 16000}
            if timestamps:
                chunks = self.processor.decode(sequences, skip_special_tokens=True)
                result["alignment"] = self.processor.align_word_timestamps(
                    chunks,
                    decoded.alignment_logits,
                    inputs["attention_mask"],
                    language="vi",
                    audio_chunk_index=chunk_index,
                )[0]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--timestamps", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    worker = CohereTranscriber(args.model_dir, args.device)
    print(json.dumps(worker.transcribe(args.audio, timestamps=args.timestamps), ensure_ascii=False))


if __name__ == "__main__":
    main()
