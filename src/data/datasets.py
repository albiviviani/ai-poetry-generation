from typing import Dict, List

from datasets import DatasetDict, load_dataset


def add_control_tokens(
    sample: Dict[str, str], text_field: str, emotion_field: str
) -> Dict[str, str]:
    emotion = sample[emotion_field]
    text = sample[text_field]
    if not text or not emotion:
        return {text_field: "", emotion_field: emotion}
    control = f"<emotion={emotion}> "
    return {text_field: control + text, emotion_field: emotion}


def load_local_poetry_dataset(
    csv_path: str,
    text_field: str,
    emotion_field: str,
    val_split: float,
    emotions: List[str],
) -> DatasetDict:
    raw = load_dataset("csv", data_files={"train": csv_path})
    filtered = raw["train"].filter(
        lambda ex: ex[text_field] and ex[emotion_field] in emotions
    )
    split = filtered.train_test_split(test_size=val_split, shuffle=True, seed=42)
    ds = DatasetDict(train=split["train"], validation=split["test"])
    return ds


def tokenize_dataset(
    ds: DatasetDict,
    tokenizer,
    max_seq_len: int,
    text_field: str,
    emotion_field: str,
) -> DatasetDict:
    def _map_fn(examples: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        texts = [
            add_control_tokens(
                {text_field: t, emotion_field: e}, text_field, emotion_field
            )[text_field]
            for t, e in zip(examples[text_field], examples[emotion_field])
        ]
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_seq_len,
            padding="max_length",
        )

    tokenized = ds.map(_map_fn, batched=True, remove_columns=ds["train"].column_names)
    return tokenized
