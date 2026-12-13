# Dataset Sources

I used 10 open-source Python projects, cloned from GitHub on 2026-11-28 with `git clone --depth 1`. I only used each project's own library folder, and left out the tests, docs, examples and any third-party code bundled with it.

| # | Project | Repository | Commit | Commit date | License | Folders used | Files (train / test) |
|---|---|---|---|---|---|---|---|
| 1 | requests: HTTP client library | https://github.com/psf/requests | `3c7baaa05ab4` | 2026-10-26 | Apache-2.0 | `src/requests/` | 13 / 6 |
| 2 | flask: Web micro-framework | https://github.com/pallets/flask | `49943b5a9441` | 2026-10-30 | BSD-3-Clause | `src/flask/` | 17 / 7 |
| 3 | click: Command-line interface toolkit | https://github.com/pallets/click | `08b803cf32ce` | 2026-11-16 | BSD-3-Clause | `src/click/` | 12 / 5 |
| 4 | rich: Rich text and formatting in the terminal | https://github.com/Textualize/rich | `3a109ccdffe5` | 2026-11-07 | MIT | `rich/` | 70 / 30 |
| 5 | httpx: Async-capable HTTP client | https://github.com/encode/httpx | `e347fb5e93b9` | 2026-11-26 | BSD-3-Clause | `httpx/` | 16 / 7 |
| 6 | attrs: Classes without boilerplate | https://github.com/python-attrs/attrs | `af29c2a4a6f6` | 2026-11-27 | MIT | `src/attr/`, `src/attrs/` | 13 / 6 |
| 7 | black: Code formatter (vendored blib2to3 excluded) | https://github.com/psf/black | `573c81eb4628` | 2026-11-27 | MIT | `src/black/`, `src/blackd/` | 20 / 8 |
| 8 | scrapy: Web crawling framework | https://github.com/scrapy/scrapy | `d2052b866c35` | 2026-11-27 | BSD-3-Clause | `scrapy/` | 141 / 60 |
| 9 | pytest: Testing framework | https://github.com/pytest-dev/pytest | `98b6887efeeb` | 2026-11-28 | MIT | `src/_pytest/`, `src/pytest/` | 55 / 24 |
| 10 | fastapi: Web API framework | https://github.com/fastapi/fastapi | `05e6df7e906c` | 2026-11-18 | MIT | `fastapi/` | 36 / 16 |

Full commit hashes, to reproduce the dataset exactly:

```
requests  https://github.com/psf/requests/tree/3c7baaa05ab4aa49cc819ce3a819d260de19c157
flask     https://github.com/pallets/flask/tree/49943b5a94413a530761350f04e896f76e8d620e
click     https://github.com/pallets/click/tree/08b803cf32ceb2ae6a772c62d5da42757a897d44
rich      https://github.com/Textualize/rich/tree/3a109ccdffe5b2d0e30684a304fbd388e99ce57b
httpx     https://github.com/encode/httpx/tree/e347fb5e93b91f7cf63a575f595f33db8d90fe20
attrs     https://github.com/python-attrs/attrs/tree/af29c2a4a6f6a874a7b9c5873f5222d131a1f8d2
black     https://github.com/psf/black/tree/573c81eb4628d376165c6c4f6e2893801c150d0f
scrapy    https://github.com/scrapy/scrapy/tree/d2052b866c35f036d00307b80208b47ba1f9aa6f
pytest    https://github.com/pytest-dev/pytest/tree/98b6887efeeb73a0b0e3703c4e313824183a7f8a
fastapi   https://github.com/fastapi/fastapi/tree/05e6df7e906c3decba377c37548019973f40bf15
```

## How the dataset was made

`prepare_dataset.py` made the `train/` and `test/` folders from these clones. A `.py` file was kept if it was valid UTF-8, parsed as Python, had at least 5 tokens, and wasn't an exact copy of a file that was already kept. Each project's files were shuffled with seed 329, and 70% went to training and 30% to testing. Splitting by file means none of the test code was seen during training.

The code gets tokenized when it's loaded (`dataset.py`) with Python's `tokenize` module. Comments and blank lines are left out, and line breaks and indentation become `<NEWLINE>`, `<INDENT>` and `<DEDENT>`.

All 10 projects use permissive licenses (MIT, BSD-3-Clause or Apache-2.0) that allow this. Their code isn't changed and is only used for training and testing.