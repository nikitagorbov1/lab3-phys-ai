# Занятие 6. Тестирование моделей

## Условия эксперимента

- Среда: MuJoCo.
- Манипулятор: Franka Panda.
- Платформа: Google Colab.
- GPU: NVIDIA Tesla T4.
- Количество эпизодов: 50 на модель.
- Seed: 999.
- Максимальная длина эпизода: 600 шагов.

Для BC реализован closed-loop inference:
модель получает изображение, предсказывает действие,
после чего среда формирует новое наблюдение.

## Результаты

| Модель | Успехи | Неудачи | Success Rate |
|---|---:|---:|---:|
| BC_1k | 37 | 13 | 74% |
| BC_10k | 44 | 6 | 88% |
| RL Expert | 49 | 1 | 98% |

![Success Rate](../screenshots/success_rate.png)

![Среднее количество шагов](../screenshots/mean_steps.png)

## Журналы экспериментов

- [BC_1k](../results/rollout_bc_1k.txt)
- [BC_10k](../results/rollout_bc_10k.txt)
- [RL Expert](../results/rollout_rl.txt)

## Видеозаписи

- [BC_1k](../results/videos/bc_1k.mp4)
- [BC_10k](../results/videos/bc_10k.mp4)
- [RL Expert](../results/videos/rl_expert.mp4)

## Вывод

BC_10k показывает более высокую успешность,
чем BC_1k. Наилучший результат получен
при использовании RL Expert.

## Визуализация работы моделей

### BC_1k

![BC_1k](../screenshots/lesson6_02_rollout_bc_1k.png)

### BC_10k

![BC_10k](../screenshots/lesson6_03_rollout_bc_10k.png)

### RL Expert

![RL Expert](../screenshots/lesson6_04_rollout_rl_expert.png)
