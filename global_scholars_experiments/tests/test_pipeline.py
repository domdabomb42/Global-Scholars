import numpy as np
import pandas as pd
import pytest

from global_scholars_experiments.data import audit
from global_scholars_experiments.metrics import summary, validate_probabilities
from global_scholars_experiments.pooling import make_pools, pooled_probabilities
from global_scholars_experiments.ensemble import fit_weights


def fixture():
    rows = []
    phrases = {"train": "A telescope captured distant galaxies before sunrise",
               "validation": "The river canoe passed beneath ancient bridges",
               "test": "Fresh bread cooled beside a kitchen window"}
    for split, family in (("train", "TF-001"), ("validation", "TF-002"), ("test", "TF-003")):
        for label in range(4):
            for n in range(5):
                rows.append(dict(tweet_id=f"{family}-{label}-{n}", text=f"{phrases[split]} {family} class {label} item {n}",
                                 split=split, task_family_id=family, prompt_id=f"{family}-{label}",
                                 assignment_id=f"{family}-{label}-{n}", batch_id=f"{family}-{label}-{n}",
                                 source="Qwen", model_id="qwen", label=label))
    return pd.DataFrame(rows)


def test_leakage_rejects_related_prompts_and_near_duplicate():
    data = fixture()
    assert audit(data)["rows"] == len(data)
    bad = data.copy(); bad.loc[20, "task_family_id"] = "TF-001"
    with pytest.raises(ValueError, match="task_family_id"):
        audit(bad)
    bad = data.copy(); bad.loc[20, "text"] = bad.loc[0, "text"] + "!"
    with pytest.raises(ValueError, match="text"):
        audit(bad)


def test_metrics_and_probability_shape():
    y = np.array([0, 1, 2, 3])
    p = np.eye(4) * .9 + .025
    p = p / p.sum(1, keepdims=True)
    m = summary(y, p, ["a", "b", "c", "d"], bootstrap=10)
    assert m["four_class_accuracy"] == 1
    assert m["binary_auroc"] == 1
    assert len(m["confusion_matrix"]) == 4
    with pytest.raises(ValueError):
        validate_probabilities(np.ones((4, 3)))


def test_disjoint_pools_and_ensemble_weights():
    frame = fixture().query("split == 'test'").reset_index(drop=True)
    pools = make_pools(frame, 5)
    used = [i for pool in pools for i in pool["indices"]]
    assert len(used) == len(set(used)) == len(frame)
    p = np.eye(4)[frame.label.to_numpy()] * .9 + .025
    p /= p.sum(1, keepdims=True)
    assert pooled_probabilities(pools, p).shape == (4, 4)
    w = fit_weights([p, np.full_like(p, .25)], frame.label.to_numpy())
    assert w[0] > w[1]


def test_neural_output_contract():
    import torch
    from global_scholars_experiments.neural import contrastive_loss, Reverse
    x = torch.randn(4, 8, requires_grad=True)
    y = Reverse.apply(x, .1).sum(); y.backward()
    assert torch.allclose(x.grad, torch.full_like(x, -.1))
    loss = contrastive_loss(x, torch.tensor([0, 0, 1, 1]),
                            torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1, 0, 1]))
    assert torch.isfinite(loss)


def test_attention_pool_output():
    from global_scholars_experiments.pooling import AttentionPool
    frame = fixture().query("split == 'train'").reset_index(drop=True)
    vectors = np.eye(4, dtype=np.float32)[frame.label.to_numpy()]
    model = AttentionPool(4).fit(frame, vectors, epochs=1)
    p = model.predict(vectors[:5])
    assert p.shape == (4,)
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1)


def test_saved_checkpoint_compatibility():
    from transformers import AutoConfig
    from global_scholars_experiments.run import checkpoint_paths
    paths = checkpoint_paths()
    assert {"BERTweet", "DeBERTa", "mBERT"}.issubset(paths)
    for name, path in paths.items():
        config = AutoConfig.from_pretrained(path)
        assert config.num_labels == 4, name
        assert tuple(config.id2label[i] for i in range(4)) == ("Original", "NoHide", "Hide", "HideSmart")
        assert (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()
