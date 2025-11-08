from src.postprocessing.gloss_aggregator import GlossAggregator, GlossSegment


def test_aggregator_merges_segments():
    aggregator = GlossAggregator(min_confidence=0.4, merge_gap_seconds=0.5, min_segment_length_seconds=0.0)
    segment = type("Seg", (), {})
    items = [
        {"segment": segment(), "prediction": {"best_label": "HELLO", "confidence": 0.8}}
    ]

    # Inject timings onto faux segment
    items[0]["segment"].start_time = 0.0
    items[0]["segment"].end_time = 1.0

    aggregated = aggregator.aggregate(items)
    assert aggregated
    assert aggregated[0].label == "HELLO"

