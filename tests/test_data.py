import pandas as pd

from ee6405_nlp.data import build_generator_dataframe, build_sentiment_dataframe, format_rewrite_prompt


def test_build_sentiment_dataframe_deduplicates_source_ids():
    df = pd.DataFrame(
        {
            "dair_ai_id": ["1", "1", "2"],
            "original_text": ["hello", "hello", "bye"],
            "original_emotion": ["joy", "joy", "sadness"],
            "emotion_type": ["joy", "joy", "grief"],
            "style": ["formal", "poetic", "formal"],
            "rewritten_text": ["Hello.", "Bright hello.", "Goodbye."],
        }
    )
    out, label2id = build_sentiment_dataframe(df)
    assert len(out) == 2
    assert set(label2id) == {"joy", "sadness"}


def test_build_generator_dataframe_uses_fine_grained_emotion_by_default():
    df = pd.DataFrame(
        {
            "dair_ai_id": ["1"],
            "original_text": ["I am nervous."],
            "original_emotion": ["fear"],
            "emotion_type": ["nervousness"],
            "style": ["formal"],
            "rewritten_text": ["I am experiencing nervousness."],
        }
    )
    out = build_generator_dataframe(df)
    assert out.loc[0, "input_text"] == "emotion: nervousness, rewrite as formal: I am nervous."


def test_format_rewrite_prompt_contract():
    assert format_rewrite_prompt("Text", "joy", "poetic") == "emotion: joy, rewrite as poetic: Text"
