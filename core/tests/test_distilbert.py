import numpy as np
import pytest
import torch

from daaf.bert_branch import (TokenizedTweetDataset, make_dataloader, normalized_entropy, softmax, top2_margin,
                              trimming_collate)
from conftest import PATHS, artefacts_ready

MODEL_DIR = PATHS.models_distilbert / "best_model"
needs_ckpt = pytest.mark.skipif(not (MODEL_DIR / "config.json").is_file(), reason="DistilBERT not trained yet (Stage 4)")


def test_uncertainty_measures():
    p = np.array([[1 / 3, 1 / 3, 1 / 3], [0.9, 0.05, 0.05]])
    ent = normalized_entropy(p)
    assert np.isclose(ent[0], 1.0) and ent[1] < 0.5
    assert np.allclose(top2_margin(p), [0.0, 0.85])
    s = softmax(np.array([[1.0, 2.0, 3.0]]))
    assert np.isclose(s.sum(), 1)


def test_trimming_collate_keeps_masked_content():
    ids = torch.tensor([[101, 5, 6, 102, 0, 0], [101, 7, 102, 0, 0, 0]])
    mask = (ids != 0).long()
    ds = TokenizedTweetDataset(ids, mask, [0, 2], ["a", "b"])
    batch = trimming_collate([ds[0], ds[1]])
    assert batch["input_ids"].shape == (2, 4) and batch["labels"].tolist() == [0, 2]
    loader = make_dataloader(ds, 2, shuffle=False)
    assert next(iter(loader))["attention_mask"].shape == (2, 4)


@needs_ckpt
def test_tokenizer_and_model_cpu_inference():
    from daaf.bert_branch import DistilBertPredictor

    pred = DistilBertPredictor(device="cpu")
    enc = pred.tokenizer(["hello world"], return_tensors="pt", padding=True)
    assert enc["input_ids"].shape[0] == 1
    assert pred.model.config.num_labels == 3
    assert not pred.model.training
    out = pred.predict(["I love this so much!", "This is horrible.", "The meeting is at 3pm."])
    probs = out[["bert_probability_negative", "bert_probability_neutral", "bert_probability_positive"]].to_numpy()
    assert probs.shape == (3, 3) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert out["bert_predicted_label"].tolist()[0] == 2 and out["bert_predicted_label"].tolist()[1] == 0
    assert ((out["bert_margin"] >= 0) & (out["bert_margin"] <= 1)).all()


@needs_ckpt
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_inference():
    from daaf.bert_branch import DistilBertPredictor

    out = DistilBertPredictor(device="cuda").predict(["great"])
    assert np.isclose(out[["bert_probability_negative", "bert_probability_neutral", "bert_probability_positive"]].sum(1).iloc[0], 1)
