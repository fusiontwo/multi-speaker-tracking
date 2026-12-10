"""Offline contract tests. Only the native dataset/collator probes load speech libraries."""
from contextlib import redirect_stderr
import copy
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from research_baseline.inference import cutset


class CutsetContract(unittest.TestCase):
    def test_all_local_routes(self):
        with patch.object(cutset, "_run", side_effect=AssertionError("unexpected runner launch")):
            for model, datasets in cutset.DATASETS.items():
                for dataset in datasets:
                    for side in ("a", "b"):
                        for mode in (("oracle", "estimated") if model == "dicow" else ("oracle",)):
                            with self.subTest(model=model, dataset=dataset, side=side, mode=mode):
                                plan = cutset.dispatch(model, dataset, mode, installation=side)
                                commands = [(Path(cmd[2]).name, *cmd[3:]) for cmd in plan["commands"]]
                                if model == "dixtral":
                                    flags = ["--independent"] if side == "b" else []
                                    expected = [("run_dixtral_asr.py", "--pinned-runtime", *flags, dataset)]
                                else:
                                    suffix = "diar-direct" if mode == "estimated" else "oracle"
                                    args = (f"dicow-{dataset}-{suffix}-ctc-native", "--installation", side)
                                    expected = [("dicow_official_full.py", *args)]
                                    if mode == "estimated":
                                        expected.insert(0, ("dicow_official_diar.py", *args))
                                        self.assertNotEqual(plan["estimated_sha256"], plan["reference_sha256"])
                                self.assertEqual(commands, expected)
        dicow = cutset.dispatch("dicow", "ami-sdm", "oracle")
        dixtral = cutset.dispatch("dixtral", "ami-sdm", "oracle")
        self.assertNotEqual(dicow["reference_sha256"], dixtral["reference_sha256"])

    def test_cli_rejects_unregistered_inputs_and_implicit_conditioning(self):
        with redirect_stderr(io.StringIO()), patch.object(cutset, "_run") as native:
            for argv in [
                ["dicow", "ami-sdm"], ["dixtral", "lsmix-1", "--conditioning", "estimated"],
                ["dicow", "custom.jsonl.gz", "--conditioning", "oracle"],
                ["dixtral", "mixer6", "--conditioning", "oracle"],
                ["dicow", "ami-sdm", "--conditioning", "oracle", "--prompt", "held out words"],
                ["dixtral", "lsmix-1", "--conditioning", "oracle", "data.eval_cutsets=[custom]"],
            ]:
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    cutset.main(argv)
            native.assert_not_called()

    def test_estimated_rejects_transcript_fields_and_roster_changes(self):
        segment = dict(channel=0, id="seg", recording_id="r", speaker="spk0", start=0.0, duration=1.0)
        cut = dict(id="r", tracks=[dict(cut=dict(supervisions=[segment]))])
        with TemporaryDirectory() as tmp:
            ref, mask = (Path(tmp) / name for name in ("ref.gz", "mask.gz"))

            def write(path, rows):
                with gzip.open(path, "wt") as stream:
                    for row in rows:
                        print(json.dumps(row), file=stream)

            annotated = copy.deepcopy(cut)
            annotated["tracks"][0]["cut"]["supervisions"][0]["text"] = "held out words"
            write(ref, [annotated])
            write(mask, [cut])
            cutset._check_masks(ref, mask)
            for key in ("text", "alignment", "custom", "tokens"):
                with self.subTest(key=key):
                    contaminated = copy.deepcopy(cut)
                    contaminated["tracks"][0]["cut"]["supervisions"][0][key] = "held out words"
                    write(mask, [contaminated])
                    with self.assertRaisesRegex(ValueError, "RTTM segment fields"):
                        cutset._check_masks(ref, mask)
            for rows in ([], [dict(cut, id="wrong")], [dict(cut, prompt="words")], [cut, cut]):
                write(mask, rows)
                with self.assertRaises(ValueError):
                    cutset._check_masks(ref, mask)

    def test_changed_reference_never_dispatches(self):
        with patch.object(cutset, "_digest", return_value="wrong"), patch.object(cutset, "_run") as native:
            for model in ("dicow", "dixtral"):
                with self.assertRaisesRegex(ValueError, "reference cutset digest"):
                    cutset.dispatch(model, "ami-sdm", "oracle", execute=True)
            native.assert_not_called()

    def test_oracle_decode_receipt_requires_oracle_masks(self):
        plan = cutset.dispatch("dicow", "lsmix-1", "oracle")
        full = Path(plan["result"])
        with TemporaryDirectory() as tmp, patch.object(cutset, "EVIDENCE", Path(tmp)):
            output = Path(tmp) / full.name
            with patch.object(cutset, "_run", side_effect=lambda _: output.write_bytes(full.read_bytes())) as native:
                cutset.dispatch("dicow", "lsmix-1", "oracle", execute=True)
                native.assert_called_once_with(plan["commands"][0])
                record = json.loads(output.read_bytes())
                record["diarization_manifest_sha256"] = "unexpected estimated mask"
                output.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "decode receipt"):
                    cutset.dispatch("dicow", "lsmix-1", "oracle", execute=True)
                self.assertEqual(native.call_count, 1)

    def test_estimated_driver_before_decode_and_fail_closed(self):
        plan = cutset.dispatch("dicow", "lsmix-2", "estimated", installation="b")
        driver, full = map(Path, (plan["driver_receipt"], plan["result"]))
        with TemporaryDirectory() as tmp, patch.object(cutset, "EVIDENCE", Path(tmp)):
            def simulate(command):
                receipt = driver if Path(command[2]).name == "dicow_official_diar.py" else full
                (Path(tmp) / receipt.name).write_bytes(receipt.read_bytes())

            with patch.object(cutset, "_run", side_effect=simulate) as native:
                cutset.dispatch("dicow", "lsmix-2", "estimated", installation="b", execute=True)
                self.assertEqual([c.args[0] for c in native.call_args_list], plan["commands"])
                native.reset_mock()
                cutset.dispatch("dicow", "lsmix-2", "estimated", installation="b", execute=True)
                native.assert_not_called()
            for changes in ({"passed": False}, {"installation": "a"}, {"diar_manifest": plan["reference_manifest"]},
                            {"manifest_sha256": "wrong"}, {"diar_manifest_sha256": "wrong"}):
                with self.subTest(changes=changes), patch.object(cutset, "_run") as native:
                    record = dict(json.loads(driver.read_bytes()), **changes)
                    (Path(tmp) / driver.name).write_text(json.dumps(record))
                    with self.assertRaises(ValueError):
                        cutset.dispatch("dicow", "lsmix-2", "estimated", installation="b", execute=True)
                    native.assert_not_called()

    def test_dixtral_uses_fixed_offline_asr_command(self):
        with patch.dict(os.environ, DIXTRAL_DECODER_PLACEMENT="staged", PYTHONOPTIMIZE="1"), \
                patch.object(subprocess, "run") as native:
            plan = cutset.dispatch("dixtral", "lsmix-2", "oracle", installation="b", execute=True)
        args, kwargs = native.call_args
        self.assertEqual(args, (plan["commands"][0],))
        self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
        self.assertNotIn("DIXTRAL_DECODER_PLACEMENT", kwargs["env"])
        self.assertNotIn("PYTHONOPTIMIZE", kwargs["env"])

    def test_cpu_reference_substitution(self):
        for model, env in (("dicow", "dicow-official-torch270"), ("dixtral", "dixtral")):
            with self.subTest(model=model):
                python = cutset.ART / "env" / env / "bin/python"
                proc = subprocess.run(
                    [str(python), "-B", "-m", "research_baseline.inference.test_cutset", "--probe", model],
                    cwd=cutset.BASE, capture_output=True, text=True, timeout=120,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                             PYTHONPATH="", PYTHONOPTIMIZE="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
                )
                self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])


def probe(model):
    """Replace held-out words and capture kwargs at model.generate without loading model weights."""
    src = "dixtral" if model == "dixtral" else "ts-asr-pristine-4f100c039dd1"
    tree = cutset.ART / "src" / src
    sys.path[:0] = [str(tree), str(tree / "src")]
    from data.collators import DataCollator
    from data.local_datasets import LhotseLongFormDataset
    from lhotse import CutSet
    import torch
    from transformers import AutoProcessor, WhisperFeatureExtractor, WhisperTokenizerFast
    from utils.trainers import CustomTrainer

    def first(path):
        return CutSet.from_cuts([next(iter(CutSet.from_file(path)))])

    plan = cutset.dispatch(model, "lsmix-1", "oracle")
    original = first(plan["reference_manifest"])
    changed = original.map(lambda c: c.map_supervisions(lambda s: s.transform_text(lambda _: "held out replacement")))
    assert next(iter(original)).supervisions[0].text != next(iter(changed)).supervisions[0].text
    local = cutset.ART / "models" / model

    def generation_inputs(batch):
        class ReachedGenerate(Exception):
            pass

        trainer = object.__new__(CustomTrainer)
        trainer.args = SimpleNamespace(predict_with_generate=True, bf16_full_eval=False, ctc_only_decoding=False)
        trainer.model = torch.nn.Module()
        trainer.model.generate = Mock(side_effect=ReachedGenerate)
        trainer.model.generation_config = SimpleNamespace()
        trainer._prepare_inputs = lambda inputs: inputs  # Tensors are already on CPU.
        with unittest.TestCase().assertRaises(ReachedGenerate):
            trainer.prediction_step(trainer.model, batch, prediction_loss_only=False)
        return trainer.model.generate.call_args.kwargs

    def compare(before, after):
        a, b = generation_inputs(before), generation_inputs(after)
        assert a.keys() == b.keys() and "labels" not in a and "idxs" not in a
        for key in a:
            if isinstance(a[key], torch.Tensor):
                assert torch.equal(a[key], b[key]), key
            else:
                assert a[key] == b[key], key

    if model == "dixtral":
        from txt_norm import get_text_norm

        processor = AutoProcessor.from_pretrained(local, local_files_only=True)
        collate = DataCollator(processor, 4000, str(local), num_soft_prompts=0, prep_for_generate=True)

        def batch(cuts):
            dataset = LhotseLongFormDataset(cuts, provide_gt_lang=True, global_lang_id="en",
                                            text_norm=get_text_norm("whisper_nsf"), use_ids_as_transcripts=False,
                                            feature_extractor=processor.feature_extractor)
            return collate([dataset[0]])

        before, after = batch(original), batch(changed)
        assert "input_ids" in before and not torch.equal(before["labels"], after["labels"])
        compare(before, after)
    else:
        from utils.general import create_lower_uppercase_mapping

        extractor = WhisperFeatureExtractor.from_pretrained(local, local_files_only=True)
        tokenizer = WhisperTokenizerFast.from_pretrained(local, local_files_only=True, predict_timestamps=True)
        tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=True)
        create_lower_uppercase_mapping(tokenizer)
        collate = DataCollator(extractor, tokenizer, tokenizer.prefix_tokens[0], 448)
        plan = cutset.dispatch(model, "lsmix-1", "estimated")
        masks = first(plan["estimated_manifest"])
        for inputs in (None, masks):
            samples = [LhotseLongFormDataset(inputs if inputs is not None else refs, references=refs,
                                             global_lang_id="en", provide_gt_lang=True,
                                             feature_extractor=extractor)[0] for refs in (original, changed)]
            before, after = samples
            assert before["transcript"].startswith(next(iter(original)).id + ",")
            assert after["transcript"] == before["transcript"]
            compare(collate([before]), collate([after]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(sys.argv[2])
    else:
        unittest.main()
