# Проблемы при выполнении

## 1. CPU/GPU dispatch error при загрузке модели (Cell 5)

**Ошибка:**
```
ValueError: Some modules are dispatched on the CPU or the disk. Make sure you have enough GPU RAM
to fit the quantized model.
```

**Причина:** Unsloth 2026.6.1 + Transformers 5.5.0 — новая версия transformers изменила поведение
`device_map="auto"`: при загрузке 4-bit модели автоматически пыталась распределить слои между GPU
и CPU, что несовместимо с bitsandbytes 4-bit квантизацией.

**Решение:** явно указать `device_map={'': 0}` — принудительно загружать все слои на GPU 0:
```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit',
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
    device_map={'': 0},  # <-- fix
)
```

---

## 2. OOM (Out of Memory) при повторном запуске Cell 5

**Ошибка:**
```
OutOfMemoryError: CUDA out of memory. Tried to allocate 5.18 GiB.
GPU 0 has a total capacity of 14.56 GiB of which 3.68 GiB is free.
Including non-PyTorch memory, this process has 10.88 GiB memory in use.
```

**Причина:** первый упавший запуск Cell 5 частично загрузил модель в VRAM и оставил ~10.88 GB
занятыми. Python kernel не освобождает VRAM автоматически. Повторный запуск Cell 5 не нашёл
достаточно свободной памяти для `caching_allocator_warmup` (новый шаг в Transformers 5.5.0).

**Решение:** `Runtime → Restart runtime` в Colab — полностью очищает VRAM и пересоздаёт kernel.
После рестарта запустить ячейки 1–5 заново.

**Вывод:** при работе с большими моделями на Colab — после любой ошибки при загрузке модели
делать Restart runtime перед повторной попыткой.

---

## 3. KeyError: 'messages' в Cell 6

**Ошибка:**
```
KeyError: 'messages'
```

**Причина:** `eval.jsonl` и `train.jsonl` используют разные форматы:
- `train.jsonl` → `{"messages": [{role, content}, ...]}` (OpenAI chat format)
- `eval.jsonl`  → `{"email": "...", "expected": {...}}` (flat format)

`evaluate_model()` изначально была написана под messages-формат, но eval данные имеют другую структуру.

**Решение:** переписать `evaluate_model()` под формат eval.jsonl:
```python
email    = ex['email']
expected = ex['expected']
```
