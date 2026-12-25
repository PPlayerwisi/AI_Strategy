# Архітектура популяції нейрогравців

## Мета

Замість одноразових поколінь створюється популяція постійних нейрогравців. Кожен нейрогравець має власні ваги, стан PPO-оптимізатора, рейтинг, невизначеність рейтингу, матчеву історію, статистику карт і метрики різноманітності дій.

Нейрогравці можуть брати участь у:

- self-play навчанні проти інших профілів;
- офлайн AI-vs-AI матчах 1v1;
- офлайн AI-vs-AI матчах 4 гравці;
- контрольних матчах проти scripted archetypes (агресивного, економічного та оборонного стилів).

PvP між людьми лишається відповідальністю вебплатформи. Пряме підключення нових custom-PPO нейрогравців до production-кімнат ще не завершене: `web_server.py` досі має власну legacy-реалізацію `GameSession`. Це окремий наступний етап міграції, а не прихована властивість поточного коду.

## Нейрогравець і версія моделі

- **Профіль** — постійна ідентичність: `agent_id`, ім'я, Elo, rating deviation, результати матчів, статистика суперників і карт, action histogram/entropy, походження.
- **Checkpoint** — незмінний знімок ваг політики, оптимізатора, конфігурації PPO, лічильника оновлень та RNG-станів.
- **Candidate checkpoint** — нова версія, яка ще не пройшла регресійне порівняння.
- **Promoted checkpoint** — версія, яка пройшла контроль або є початковим checkpoint нового профілю.

Реєстр: `selfplay_pool/neuroplayers/registry.json`.
Чекпойнти: `selfplay_pool/neuroplayers/checkpoints/`.
Сортування профілів за замовчуванням відбувається за рейтингом, а не за номером покоління.

За замовчуванням bootstrap створює перші 5 профілів; до 50 їх можна розширити командою `--bootstrap --population 50`. Вони мають незалежні ваги й optimizer state. Стартова мережа може бути попередньо навчена на старому telemetry-файлі через behavior cloning. Перші п'ять профілів отримують м'які відмінності PPO-гіперпараметрів (balanced/economic/aggressive/defensive/experimental), а не жорстко прописану поведінку. Ці теги — початкові навчальні стимули; реальний стиль має виникати й вимірюватися в процесі матчів.

## Власний PPO

`neuroplayer_model.py` не залежить від Stable-Baselines3 для нової системи. Реалізовано:

- residual CNN для просторових каналів;
- окремий encoder глобальних ознак;
- actor і critic;
- legal-action masking під час sampling і під час обчислення PPO log-probability;
- rollout buffer;
- Generalized Advantage Estimation (GAE);
- clipped PPO objective;
- value loss та entropy bonus;
- gradient clipping і target-KL early stop;
- збереження/відновлення optimizer state та RNG state.

Мережа приймає просторові входи різного розміру, у межах підтримуваної гри (10–64 клітинки на сторону), а не фіксований вектор 18×18. Різнорозмірні карти можуть входити в один minibatch через padding і valid-area mask. Маска padding повторно застосовується після кожного просторового етапу, а нормалізація не залежить від загальної padded-площі.

Вхід політики:

- 32 просторові канали;
- 41 глобальна ознака;
- маска з 30 допустимих дій.

Глобальні ознаки включають тип/стан поточної сутності, економіку, контекст матчу та до трьох суперників у 4-player режимі. Слоти суперників впорядковуються за канонічною геометричною позицією, а не за faction ID. У observation не передаються seed, map ID або provenance генератора.

Важливо: поточна модель отримує локальне рішення на рівні поточної сутності (unit/tower/spawn). Повний хід складається з послідовності таких рішень. Це відповідає наявному API правил гри, але стратегічна якість залежить від того, чи достатньо глобальних ознак і reward-сигналу для довгострокового планування.

## Прегенеровані карти

Тренування та оцінювання використовують тільки готові карти з `map_repository/`. Під час матчу terrain завантажується з NPZ-артефакту. Seed є лише provenance під час офлайн-генерації, map ID — метадані; жодне з них не передається мережі.

Підтримувані split-и:

- `train` — PPO-тренування;
- `validation` — проміжні перевірки;
- `evaluation` — незмінний набір для порівняння checkpoint-ів;
- `challenge` — stress-test набір.

Кожен map asset має SHA-256; однаковий map ID не можна використати для заміни карти іншим terrain. Manifest зберігає розмір, кількість гравців, provenance та описову оцінку складності. Difficulty rating використовується лише для помірного sampling bias карт, на яких поточна популяція грає гірше; він не потрапляє в observation.

Приклад підготовки наборів:

```bash
# Двогравцеві мапи: split-и створюються з непересічними діапазонами seed.
python map_repository.py --split train --players 2 --count 1000 --sizes 14 18 22 26
python map_repository.py --split validation --players 2 --count 150 --sizes 14 18 22 26 --start-seed 50000
python map_repository.py --split evaluation --players 2 --count 300 --sizes 14 18 22 26 --start-seed 70000
python map_repository.py --split challenge --players 2 --count 150 --sizes 14 18 22 26 --start-seed 90000

# Чотиригравцеві мапи — окремий набір.
python map_repository.py --split train --players 4 --count 500 --sizes 18 22 26
python map_repository.py --split validation --players 4 --count 100 --sizes 18 22 26 --start-seed 110000
python map_repository.py --split evaluation --players 4 --count 150 --sizes 18 22 26 --start-seed 120000
python map_repository.py --split challenge --players 4 --count 100 --sizes 18 22 26 --start-seed 140000
```

Кількість карт у будь-якому split скінченна, але repository можна поповнювати новими пакетами. Seed не є ознакою політики. Щоб перевірити узагальнення, `evaluation` і `challenge` мають бути відокремлені від `train` і не використовуватися для PPO update.

## Self-play, рейтинг і AI-vs-AI

`NeuroplayerTrainingManager` вибирає суперників, віддаючи перевагу близькому рейтингу, але залишає частку exploration і намагається не повторювати нещодавніх суперників. Для 2-player match learner грає проти одного профілю; для 4-player — проти трьох профілів.

Результат матчу береться тільки з `MicroRTSEnv.get_match_winner()`. У тому числі використовується наявний офіційний tie-break після ліміту ходів. Оцінки армії/економіки/території зберігаються як діагностика, але не підміняють переможця.

Рейтинги оновлюються після реальних матчів. У 4-player match переможець отримує один match win, кожен інший учасник — один loss; Elo-подібний перерахунок порівнює переможця з усіма опонентами на основі rating snapshot до матчу.

`evaluate_neuroplayers.py` запускає offline AI-vs-AI матчі на `evaluation` map bank. У 1v1 проводиться round-robin між максимум вісьмома профілями, рівномірно вибраними по всій рейтинговій таблиці; параметр `--games` задає кількість ігор на кожну пару. У 4-player обирається четвірка, розподілена по рейтинговому діапазону, і проводиться задана кількість матчів цієї групи. Можна передати конкретний список через `--agent-ids` (для 4-player потрібно рівно чотири ID). Під час матчів фракції ротуються. AI-vs-AI результати оновлюють рейтинги, карту-статистику та action-entropy кожного профілю.

## Відбір checkpoint-ів і PBT

Після PPO rollout новий checkpoint спершу зберігається як candidate. У 1v1 його грають проти incumbent на тих самих прегенерованих evaluation maps зі зміною сторін. У 4-player candidate і incumbent змагаються в одній грі з двома фіксованими профілями; faction assignments ротуються. Candidate проходить базовий gate при score не нижче 0.40.

Якщо evaluation bank або потрібні контрольні суперники відсутні, candidate блокується, а чинний checkpoint зберігається. Початковий checkpoint профілю може бути створений зі статусом `unverified`.

PBT бере ваги/optimizer від сильнішого донора, вносить невелике збурення та змінює learning rate. Це створює candidate для цільового профілю; особистий agent ID, рейтинг, матчі й історія цілі не перезаписуються. Новий варіант проходить той самий regression gate.

## Діагностика

Реєстр накопичує:

- Elo та rating deviation;
- win/loss/game counts;
- результати проти конкретних суперників;
- результативність за картами;
- середню довжину матчу;
- action histogram, action entropy та normalized entropy (оновлюються з тренувальних і AI-vs-AI матчів);
- PPO policy/value loss, entropy, approximate KL і clip fraction;
- candidate/promoted/rejected checkpoint history та lineage.

Scripted archetype probes (aggressive/economic/defensive) дають контрольні стилі для перевірки експлуатаційних слабкостей. Вони доступні окремо через `evaluate_neuroplayers.py --probe-baselines <agent_id>`; за замовчуванням використовується split `challenge`. Це діагностика, а не автоматичний promotion gate і не замінює тестування проти людей. Confidence-aware DDA реалізований як `choose_dda_opponent()` у `neuroplayer_registry.py`: він враховує невизначеність рейтингу людини та цільову очікувану ймовірність перемоги 40–60%. Поки що це ядро підбору між матчами, а не підключена до production-вебкімнат функція.

## Запуск

```bash
# Створити 50 профілів.
python train_manager.py --bootstrap --population 50

# Навчити один профіль.
python train_manager.py --agent-id <agent_id> --steps 2048 --updates 1 --players 2

# Один цикл для всієї популяції.
python train_manager.py --train --steps 2048 --updates 1 --players 2

# 1v1 AI-vs-AI round-robin: до восьми профілів, 20 матчів на кожну пару.
python evaluate_neuroplayers.py --players 2 --games 20

# Цільовий 1v1 турнір між вказаними профілями.
python train_manager.py --ai-vs-ai --players 2 --games 20 --agent-ids np_ID1,np_ID2,np_ID3

# 4-player AI-vs-AI: чотири профілі, фракції ротуються.
python evaluate_neuroplayers.py --players 4 --games 40

# Перевірка слабкостей проти агресивного, економічного й оборонного стилів.
python evaluate_neuroplayers.py --probe-baselines np_AGENT_ID --split challenge --games-per-style 30

# PBT refresh для п'яти профілів.
python train_manager.py --pbt --pbt-count 5

# Окремий evaluation shortcut.
python evaluate_neuroplayers.py --players 2 --games 20
```

Перед тренуванням обов'язково створити відповідний `train` map bank. Перед будь-якими новими PPO-кандидатами потрібно також створити відповідний `evaluation` bank; без нього incumbent не буде замінено. Для `--players 4` потрібні окремі 4-player `train` та `evaluation` split-и. Validation і challenge набори не використовуються для PPO update.

## Поточні межі реалізації

1. **Онлайн GameSession ще не мігрований.** Вебплатформа досі має окрему реалізацію правил і старий loader. Custom-PPO профілі ще не доступні як production opponents у PvE кімнатах; PvP telemetry також не конвертована у повні траєкторії нового observation schema.
2. **Людська telemetry наразі використовується лише як legacy behavior-cloning warm-start.** Повний ingestion transition-ів `observation/action/reward/next_observation/done` із PvP/PvE сесій — наступний етап після уніфікації engine.
3. **Повний Gymnasium end-to-end run у review-середовищі не виконаний:** у середовищі перевірки відсутні `gymnasium` і `stable-baselines3`. Tensor/PPO/checkpoint, registry, map repository та sampling тести виконані. Для повного запуску встановити залежності з `requirements.txt`.
4. **Security робота свідомо відкладена**, як домовилися. До публічного запуску її потрібно повернути в план.

## Тести

```bash
python -m py_compile neuroplayer_model.py neuroplayer_registry.py map_repository.py neuroplayer_evaluator.py neuroplayer_trainer.py microrts_env.py ai_strategist.py train_manager.py
python -m unittest discover -s tests -v
python check_installation.py --players 2 --split train
```


## Mode isolation and registry safety

`1v1` and `4p` are separate populations. Registry assignment is locked after training history exists. Trainer, opponent selection, PBT, AI-vs-AI evaluation, baseline probes and checkpoint metadata enforce the expected player count. Legacy checkpoints without mode metadata remain loadable only when the registry assignment is correct.

Registry writes use an OS-level inter-process lock, per-write unique temporary files and retry-on-sharing-violation atomic replacement. An unreadable existing registry now raises an explicit error instead of being treated as an empty population.
