"""Load the pinned DiCoW decoder with candidate-sized CTC scratch buffers."""
import hashlib
import importlib.util
import sys


def load_decoder(package, weights):
    path = weights / "decoding.py"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "b713399e01804690b84eea5e4cd58d5c475d8da4217835478a364bff15243f46":
        raise ValueError("Unrecognized released DiCoW CTC decoder")
    source = raw.decode()
    # __call__ slices both recurrence arrays to the number of scored candidates
    # before its first read. Keep the same candidates, EOS handling and scores.
    changes = [
        ("def __init__(self, x, blank, eos):", "def __init__(self, x, blank, eos, max_num_labels):"),
        ("self.max_num_labels = x.shape[2]", "self.max_num_labels = max_num_labels"),
        ("            eos_token_id,\n        )", "            eos_token_id, ctc_tokens_to_score,\n        )"),
        ("""self.tmp_ctc_states[to_be_decoded] = (self.tmp_ctc_states[to_be_decoded].permute(0, 2, 3, 1)
                                              .scatter(3, ids_to_score[to_be_decoded].unsqueeze(1).unsqueeze(1)
                                                       .repeat(1, *ctc_states_local.shape[1:3], 1), ctc_states_local)
                                              .permute(0, 3, 1, 2))""",
         """rows = torch.where(to_be_decoded)[0][:, None]
        self.tmp_ctc_states[rows, ids_to_score[to_be_decoded]] = ctc_states_local.permute(0, 3, 1, 2)"""),
    ]
    for original, replacement in changes:
        if source.count(original) != 1:
            raise ValueError("Unexpected upstream CTC source")
        source = source.replace(original, replacement)
    name = package + ".decoding"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, f"<{name}:candidate-sized-scratch>", "exec"), module.__dict__)
    sys.modules[name] = module
