# Physical AI — Практика №3

## Behaviour Cloning для Franka Panda

Практическая работа посвящена обучению с подражанием
(Imitation Learning) на примере задачи захвата
и перемещения кубика манипулятором Franka Panda.

## Используемые технологии

- Python
- PyTorch
- MuJoCo
- ResNet18
- LeRobot
- TensorBoard
- Google Colab
- NVIDIA Tesla T4

## Цель работы

Исследовать влияние количества демонстраций
на качество управления роботом и сравнить
Behaviour Cloning с RL Expert.

## Датасеты

| Датасет | Эпизоды | Кадры |
|---|---:|---:|
| train_1k | 1000 | 44670 |
| train_10k | 10000 | 456149 |
| eval | 200 | 9299 |

Использованы готовые датасеты и чекпоинты курса.

[Исходные материалы](https://disk.yandex.ru/d/0mJcJ3Gsg9hiwQ)

## Визуализация демонстрационного эпизода

![Эпизод](results/episode_frames.png)

## Результаты экспериментов

Каждая модель протестирована на 50 эпизодах
с одинаковым набором начальных условий.

| Модель | Успехи | Неудачи | Success Rate |
|---|---:|---:|---:|
| BC_1k | 37 | 13 | 74% |
| BC_10k | 44 | 6 | 88% |
| RL Expert | 49 | 1 | 98% |

![Success Rate](screenshots/success_rate.png)

## Сравнение ошибок моделей

| Модель | Train Loss | Eval Loss |
|---|---:|---:|
| BC_1k | 0.001896 | 0.033987 |
| BC_10k | 0.001801 | 0.018064 |

![Eval Loss](screenshots/eval_loss.png)

## Видеодемонстрации

- [BC_1k](results/videos/bc_1k.mp4)
- [BC_10k](results/videos/bc_10k.mp4)
- [RL Expert](results/videos/rl_expert.mp4)

## Отчёты по занятиям

| Занятие | Отчёт |
|---|---|
| 3 | [Структура эпизода](reports/lesson3_episode_structure.md) |
| 4 | [Анализ датасетов](reports/lesson4_datasets.md) |
| 5 | [Behaviour Cloning](reports/lesson5_training.md) |
| 6 | [Тестирование моделей](reports/lesson6_rollout_summary.md) |
| 7 | [Итоговые выводы](reports/lesson7_conclusions.md) |

## Структура репозитория

- `code/` — программный код.
- `reports/` — отчёты по занятиям.
- `results/` — результаты экспериментов и видео.
- `screenshots/` — графики и скриншоты.

## Вывод

Увеличение количества демонстраций с 1000 до 10000
повысило Success Rate с 74% до 88% и снизило
Eval Loss примерно на 46,8%.

RL Expert показал наилучший результат — 98%,
используя привилегированное состояние среды.

Для выполнения работы использованы готовые
датасеты, чекпоинты и журналы обучения курса.
Инференс и оценка моделей выполнены самостоятельно
в Google Colab.

## Автор

Никита Горбов

## Запуск проекта

Установить зависимости:

    pip install -r requirements.txt

Скачать готовые чекпоинты курса и разместить их
в папке checkpoints.

Чекпоинт rl_expert.pt взять из оригинального
репозитория курса.

Перейти в директорию с программным кодом:

    cd code

Запуск BC_1k:

    python inference.py --checkpoint ../checkpoints/bc_1k/best.pt --model bc --episodes 50 --seed 999

Запуск BC_10k:

    python inference.py --checkpoint ../checkpoints/bc_10k/best.pt --model bc --episodes 50 --seed 999

Запуск RL Expert:

    python inference.py --checkpoint ../checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999

## Источник программного кода

Базовая среда симуляции и архитектуры моделей
предоставлены Яндекс Практикумом.

Реализован BC-инференс, проведены эксперименты,
подготовлены визуализации и сравнительный анализ.

Оригинальный репозиторий курса:
https://git.sourcecraft.dev/practicum/ap-physiclaai-3
