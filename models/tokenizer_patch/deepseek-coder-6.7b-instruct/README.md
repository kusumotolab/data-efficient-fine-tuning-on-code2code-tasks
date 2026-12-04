# DeepSeek-Coder tokenizer patch

`scripts/setup_base_models.sh` copies these two files over the ones downloaded from
`deepseek-ai/deepseek-coder-6.7b-instruct`. All DeepSeek results in this package were
produced with them.

Why: with transformers 5.x the original tokenizer is loaded as `LlamaTokenizer(Fast)`, whose
pre-tokenizer is overwritten with `Metaspace` on every load. Spaces and line breaks are then
dropped during tokenization (`"public void METHOD_1 ( )"` becomes `public`, `void`, `METHOD`,
`_`, `1`, `(){`), both in the prompt and in the generated code.

What was changed
- `tokenizer_config.json`: `tokenizer_class` changed from `LlamaTokenizerFast` to
  `PreTrainedTokenizerFast` (the only change to the Hugging Face file).
- `tokenizer.json`: the Hugging Face file with its `post_processor` changed to
  "ByteLevel, then prepend BOS (`<｜begin▁of▁sentence｜>`)", which matches the original
  `add_bos_token: true` behaviour under transformers 4. No BOS is added with
  `add_special_tokens=False`. (The file was saved again by `tokenizers`, so the serialisation
  of the `model` section also differs from the downloaded file.)

`evaluation/calculate_codebleu.py --check-whitespace` aborts if whitespace is lost.
