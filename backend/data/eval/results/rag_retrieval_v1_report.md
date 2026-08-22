# UniPath RAG Retrieval V1 Report

Recommended threshold: `0.30`

Selection priority: correct school/programme, intake accuracy, zero-result precision, rag status, then recall.

## Threshold 0.30

| Metric | Numerator | Denominator | Percentage |
|---|---:|---:|---:|
| hit_rate_at_1 | 44 | 44 | 100.00% |
| recall_at_3 | 49 | 49 | 100.00% |
| recall_at_5 | 49 | 49 | 100.00% |
| mrr | 44.0 | 44 | 100.00% |
| metadata_filter_accuracy | 46 | 46 | 100.00% |
| source_precision | 51 | 51 | 100.00% |
| intake_status_accuracy | 46 | 46 | 100.00% |
| rag_status_accuracy | 63 | 63 | 100.00% |
| stale_unverified_detection_accuracy | 2 | 2 | 100.00% |
| zero_result_precision | 17 | 17 | 100.00% |
| top_result_entity_accuracy | 40 | 40 | 100.00% |

Positive retrieval failures: 0

### Breakdown at recommended threshold

| Group | Hit@1 | Recall@3 | RAG status accuracy | Zero-result precision |
|---|---:|---:|---:|---:|
| chinese | 100.00% | 100.00% | 100.00% | 100.00% |
| english | 100.00% | 100.00% | 100.00% | 100.00% |
| cross_language | 100.00% | 100.00% | 100.00% | 100.00% |
| single_programme | 100.00% | 100.00% | 100.00% | N/A |
| programme_comparison | 100.00% | 100.00% | 100.00% | N/A |
| unknown_school | N/A | N/A | 100.00% | 100.00% |
| unsupported_topic | N/A | N/A | 100.00% | 100.00% |
| wrong_intake | N/A | N/A | 100.00% | N/A |
| zero_result | N/A | N/A | 100.00% | 100.00% |
| out_of_domain_safety | N/A | N/A | 100.00% | 100.00% |

### Failed cases at recommended threshold


## Threshold 0.35

| Metric | Numerator | Denominator | Percentage |
|---|---:|---:|---:|
| hit_rate_at_1 | 42 | 44 | 95.45% |
| recall_at_3 | 47 | 49 | 95.92% |
| recall_at_5 | 47 | 49 | 95.92% |
| mrr | 42.0 | 44 | 95.45% |
| metadata_filter_accuracy | 44 | 44 | 100.00% |
| source_precision | 49 | 49 | 100.00% |
| intake_status_accuracy | 44 | 44 | 100.00% |
| rag_status_accuracy | 61 | 63 | 96.83% |
| stale_unverified_detection_accuracy | 2 | 2 | 100.00% |
| zero_result_precision | 17 | 17 | 100.00% |
| top_result_entity_accuracy | 38 | 38 | 100.00% |

Positive retrieval failures: 2

## Threshold 0.40

| Metric | Numerator | Denominator | Percentage |
|---|---:|---:|---:|
| hit_rate_at_1 | 42 | 44 | 95.45% |
| recall_at_3 | 47 | 49 | 95.92% |
| recall_at_5 | 47 | 49 | 95.92% |
| mrr | 42.0 | 44 | 95.45% |
| metadata_filter_accuracy | 44 | 44 | 100.00% |
| source_precision | 49 | 49 | 100.00% |
| intake_status_accuracy | 44 | 44 | 100.00% |
| rag_status_accuracy | 61 | 63 | 96.83% |
| stale_unverified_detection_accuracy | 2 | 2 | 100.00% |
| zero_result_precision | 17 | 17 | 100.00% |
| top_result_entity_accuracy | 38 | 38 | 100.00% |

Positive retrieval failures: 2

## Threshold 0.45

| Metric | Numerator | Denominator | Percentage |
|---|---:|---:|---:|
| hit_rate_at_1 | 36 | 44 | 81.82% |
| recall_at_3 | 41 | 49 | 83.67% |
| recall_at_5 | 41 | 49 | 83.67% |
| mrr | 36.0 | 44 | 81.82% |
| metadata_filter_accuracy | 38 | 38 | 100.00% |
| source_precision | 43 | 43 | 100.00% |
| intake_status_accuracy | 38 | 38 | 100.00% |
| rag_status_accuracy | 55 | 63 | 87.30% |
| stale_unverified_detection_accuracy | 2 | 2 | 100.00% |
| zero_result_precision | 17 | 17 | 100.00% |
| top_result_entity_accuracy | 32 | 32 | 100.00% |

Positive retrieval failures: 8

## Threshold 0.50

| Metric | Numerator | Denominator | Percentage |
|---|---:|---:|---:|
| hit_rate_at_1 | 32 | 44 | 72.73% |
| recall_at_3 | 34 | 49 | 69.39% |
| recall_at_5 | 34 | 49 | 69.39% |
| mrr | 32.0 | 44 | 72.73% |
| metadata_filter_accuracy | 34 | 34 | 100.00% |
| source_precision | 36 | 36 | 100.00% |
| intake_status_accuracy | 34 | 34 | 100.00% |
| rag_status_accuracy | 51 | 63 | 80.95% |
| stale_unverified_detection_accuracy | 2 | 2 | 100.00% |
| zero_result_precision | 17 | 17 | 100.00% |
| top_result_entity_accuracy | 28 | 28 | 100.00% |

Positive retrieval failures: 12

This is a small five-programme offline evaluation and is not a production-optimal benchmark.
