# Tier 1 - exact hash comparison

TT clips scanned: **120012**; CV reference clips available: **288407**

| status | count | % of TT |
|---|---:|---:|
| identical_bytes | 112801 | 93.99 |
| no_cv_reference_available | 7211 | 6.01 |
| pcm_equal_after_bytes_differ | 0 | 0.00 |

## By locale prefix

| locale | status | count |
|---|---|---:|
| zh-TW | identical_bytes | 84515 |
| zh-CN | identical_bytes | 28286 |
| zh-CN | no_cv_reference_available | 7211 |

`identical_bytes` means MD5 **and** SHA-256 of the MP3 file in the TT tar equal those of the
Common Voice clip with the same filename, i.e. the file was copied without re-encoding.
`no_cv_reference_available` means no mirror on disk contains that Common Voice clip (coverage gap,
not evidence of originality).
