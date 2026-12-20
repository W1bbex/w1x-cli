"""Static catalog data and typing definitions for downloadable Ollama models."""
from __future__ import annotations

from typing import TypedDict


class CatalogItem(TypedDict):
    category: str
    name: str
    size_gb: float
    vram_min: float
    note: str


MODEL_CATALOG: list[CatalogItem] = [
    # ── 1B–4B: Lightweight and fast (fit fully in VRAM) ─────────────────────
    {
        "category": "light",
        "name": "qwen3.5:4b",
        "size_gb": 3.2,
        "vram_min": 3.5,
        "note": "Qwen 3.5 4B — умная и сбалансированная модель. Отличный универсальный помощник",
    },
    {
        "category": "light",
        "name": "gemma3:4b",
        "size_gb": 3.1,
        "vram_min": 3.5,
        "note": "Google Gemma 3 4B — четкое следование инструкциям, логика и качественный код",
    },
    {
        "category": "light",
        "name": "phi4-mini:latest",
        "size_gb": 2.3,
        "vram_min": 2.8,
        "note": "Microsoft Phi-4 Mini 3.8B — рекорды по математике и STEM-задачам в малом весе",
    },
    {
        "category": "light",
        "name": "llama3.2:3b",
        "size_gb": 1.9,
        "vram_min": 2.5,
        "note": "Meta Llama 3.2 3B — компактная и шустрая, мгновенные ответы на любом ПК",
    },
    {
        "category": "light",
        "name": "ministral-3:3b",
        "size_gb": 2.8,
        "vram_min": 3.2,
        "note": "Mistral AI Ministral 3B — оптимизирована под работу с инструментами и вызовами",
    },
    {
        "category": "light",
        "name": "smollm2:1.7b",
        "size_gb": 1.1,
        "vram_min": 1.8,
        "note": "Hugging Face SmolLM2 1.7B — ультралегкая модель с молниеносной генерацией",
    },
    {
        "category": "light",
        "name": "nemotron-3-nano:4b",
        "size_gb": 2.6,
        "vram_min": 3.2,
        "note": "NVIDIA Nemotron 3 Nano 4B — высокая точность структурирования и синтеза ответов",
    },
    {
        "category": "light",
        "name": "granite4.1:3b",
        "size_gb": 2.0,
        "vram_min": 2.6,
        "note": "IBM Granite 4.1 3B — корпоративная модель для документации и точных фактов",
    },

    # ── 7B–9B: Medium (general-purpose workhorses) ──────────────────────────
    {
        "category": "medium",
        "name": "deepseek-r1:7b",
        "size_gb": 4.4,
        "vram_min": 6.3,
        "note": "DeepSeek R1 7B — цепочки рассуждений (CoT). Пошагово решает логические задачи",
    },
    {
        "category": "medium",
        "name": "qwen2.5:7b",
        "size_gb": 4.4,
        "vram_min": 6.6,
        "note": "Alibaba Qwen 2.5 7B — великолепный русский язык, аналитика, эрудиция и диалоги",
    },
    {
        "category": "medium",
        "name": "qwen2.5-coder:7b",
        "size_gb": 4.7,
        "vram_min": 6.6,
        "note": "Qwen 2.5 Coder 7B — лидер среди 7B по написанию кода, рефакторингу и поиску багов",
    },
    {
        "category": "medium",
        "name": "llama3.1:8b",
        "size_gb": 4.7,
        "vram_min": 6.8,
        "note": "Meta Llama 3.1 8B — золотой стандарт открытого ИИ с контекстом до 128k токенов",
    },
    {
        "category": "medium",
        "name": "qwen3.5:9b",
        "size_gb": 6.1,
        "vram_min": 7.5,
        "note": "Qwen 3.5 9B — топовый интеллект в среднем классе, превосходит большинство 7B",
    },
    {
        "category": "medium",
        "name": "mistral:7b",
        "size_gb": 4.1,
        "vram_min": 6.2,
        "note": "Mistral 7B v0.3 — классическая быстрая европейская модель общего назначения",
    },
    {
        "category": "medium",
        "name": "hermes3:8b",
        "size_gb": 4.9,
        "vram_min": 7.0,
        "note": "Nous Hermes 3 8B — лучшая для живого общения, ролевых диалогов и креатива",
    },
    {
        "category": "medium",
        "name": "gemma2:9b",
        "size_gb": 5.5,
        "vram_min": 7.2,
        "note": "Google Gemma 2 9B — сильная аналитическая модель с высокой плотностью знаний",
    },
    {
        "category": "medium",
        "name": "starcoder2:7b",
        "size_gb": 4.1,
        "vram_min": 6.2,
        "note": "BigCode StarCoder2 7B — обучена на 600+ языках программирования и GitHub коде",
    },

    # ── 12B–22B: Advanced and professional ──────────────────────────────────
    {
        "category": "heavy",
        "name": "mistral-nemo:12b",
        "size_gb": 7.1,
        "vram_min": 9.0,
        "note": "Mistral NeMo 12B (NVIDIA + Mistral) — 128k контекст, отличная многоязычность",
    },
    {
        "category": "heavy",
        "name": "phi4:latest",
        "size_gb": 9.1,
        "vram_min": 10.5,
        "note": "Microsoft Phi-4 14B — передовая модель для сложных математических и научных задач",
    },
    {
        "category": "heavy",
        "name": "qwen2.5:14b",
        "size_gb": 9.0,
        "vram_min": 10.5,
        "note": "Qwen 2.5 14B — профессиональный уровень рассуждений и анализа больших текстов",
    },
    {
        "category": "heavy",
        "name": "qwen2.5-coder:14b",
        "size_gb": 9.0,
        "vram_min": 10.5,
        "note": "Qwen 2.5 Coder 14B — уровень Senior-разработчика: сложные алгоритмы и архитектура",
    },
    {
        "category": "heavy",
        "name": "deepseek-r1:14b",
        "size_gb": 9.0,
        "vram_min": 10.5,
        "note": "DeepSeek R1 14B — глубокие цепочки рассуждений для сложных головоломок и кода",
    },
    {
        "category": "heavy",
        "name": "codestral:22b",
        "size_gb": 13.0,
        "vram_min": 15.0,
        "note": "Mistral Codestral 22B — мощная специализированная модель для программирования",
    },

    # ── 27B–70B: Flagship heavyweights (red zone) ───────────────────────────
    {
        "category": "flagship",
        "name": "qwen2.5:32b",
        "size_gb": 20.0,
        "vram_min": 21.0,
        "note": "Qwen 2.5 32B — флагманское качество (уровень GPT-4o). Требует 24 GB памяти",
    },
    {
        "category": "flagship",
        "name": "deepseek-r1:32b",
        "size_gb": 20.0,
        "vram_min": 21.0,
        "note": "DeepSeek R1 32B — мощнейшая открытая модель для логики и доказательств",
    },
    {
        "category": "flagship",
        "name": "gemma3:27b",
        "size_gb": 17.0,
        "vram_min": 18.5,
        "note": "Google Gemma 3 27B — флагман от Google для анализа огромных документов",
    },
    {
        "category": "flagship",
        "name": "command-r:latest",
        "size_gb": 20.0,
        "vram_min": 22.0,
        "note": "Cohere Command R 35B — чемпион по поиску по документам (RAG) и интеграциям",
    },
    {
        "category": "flagship",
        "name": "llama3.3:70b",
        "size_gb": 43.0,
        "vram_min": 45.0,
        "note": "Meta Llama 3.3 70B — супертяжеловес. Требует 64+ GB RAM или несколько GPU",
    },

    # ── Vision and multimodal ───────────────────────────────────────────────
    {
        "category": "vision",
        "name": "llava:7b",
        "size_gb": 4.7,
        "vram_min": 6.5,
        "note": "LLaVA 1.6 7B — распознавание изображений, чтение скриншотов и графиков",
    },
    {
        "category": "vision",
        "name": "minicpm-v:latest",
        "size_gb": 5.5,
        "vram_min": 7.0,
        "note": "MiniCPM-V 2.6 — высокая детализация OCR, распознает текст с фото и диаграммы",
    },

    # ── Uncensored (abliterated) ────────────────────────────────────────────
    {
        "category": "uncensored",
        "name": "huihui_ai/qwen3.5-abliterated:4b",
        "size_gb": 3.1,
        "vram_min": 3.5,
        "note": "Qwen 3.5 4B Abliterated — сняты корпоративные фильтры, свободные ответы",
    },
    {
        "category": "uncensored",
        "name": "huihui_ai/qwen2.5-abliterate:7b-instruct-q4_K_M",
        "size_gb": 4.4,
        "vram_min": 6.6,
        "note": "Qwen 2.5 7B Abliterated — 7B без цензуры, прямые ответы на любые темы",
    },
    {
        "category": "uncensored",
        "name": "huihui_ai/deepseek-r1-abliterated:8b",
        "size_gb": 4.9,
        "vram_min": 7.0,
        "note": "DeepSeek R1 8B Abliterated — рассуждения без цензуры и ограничений",
    },

    # ── Manual input ────────────────────────────────────────────────────────
    {
        "category": "custom",
        "name": "Ввести своё имя модели...",
        "size_gb": 0,
        "vram_min": 0,
        "note": "Любой тег из библиотеки Ollama, например: solar-pro, codellama, dolphin3",
    },
]
