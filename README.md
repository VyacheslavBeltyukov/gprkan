# gprkan — розпізнавання типів мін за георадарними даними: автоенкодер + CNN/KAN

Код і протоколи експериментів до статті Р. М. Пелещака, В. Р. Бельтюкова «Порівняльний аналіз нейромережевих архітектур
для розпізнавання типів мін за георадарними даними з урахуванням характеристик ґрунту»
(*Comparative analysis of neural network architectures for landmine type recognition from ground-penetrating radar data
considering soil characteristics*), НУ «Львівська політехніка».

Система двоетапна.
1. **Виявлення.** Двопрохідний згортковий автоенкодер (`x → z1 → x̂ → z2`, оцінка `A(x) = MSE(z1, z2)`) навчається
   лише на чистому ґрунті, тому розмічені міни для цього етапу не потрібні.
2. **Розпізнавання типу** (клатер / AT / AP / BAP; у коді є опційний клас M14 — `make_inputs.py --classes ... M14`, у статті та опублікованому наборі його немає): CNN-ознаки + голова KAN (порівнюється з MLP тієї ж кількості
   параметрів, лінійною головою, SVM, RF, класифікаторами на ознаках AE і наскрізною CNN без автоенкодера).

Дані: 312 синтетичних B-scan gprMax (6 ґрунтів за моделлю Пеплінскі) і реальна зйомка (66 профілів).

## Структура
```
gprkan/                 бібліотека: preprocess, data, models (DualAutoencoder, KAN, HybridCNN, ...), features, train, efficiency, config
scripts/
  01_real_anomaly.py      етап 1 на реальних даних (абляція передоброблення: --tvg-alpha, --depth-max)
  02_classify_mines.py    етапи 1+2 на синтетиці: усі системи, k-fold / leave-one-soil-out, ґрунти, FLOPs, час
  03_make_figures.py      приклади B-scan, матриці помилок, F1 за ґрунтами, AUC реальних даних
  04_stats.py             bootstrap-інтервали, Вілкоксон + Холм, виправлений t-тест Надо–Бенджіо
  05_learning_curves.py   криві навчання (AE, класифікатор 2-го етапу; синтетика і реальні дані)
  06_sensitivity.py       чутливість до гіперпараметрів (lr, партія, латентний простір AE, сітка/ширина KAN)
  07_real_depth_nested.py вибір вікна глибини на реальних даних у вкладеній крос-валідації
  08_eda_figures.py       розвідувальний аналіз: профілі, амплітуда за глибиною, ґрунти, фізика ґрунту vs якість
  09_paper_figures.py     рисунки 2–8 статті (--lang ua|en) з готових результатів, без навчання
  10_gate_calibration.py  гейт на невідомому ґрунті (LOSO): зсув шкали A(x) і калібрування порога за чистими профілями ділянки
  11_efficiency_hybrid.py параметри, FLOPs і час на CPU для всіх систем табл. 3 (без навчання) → results/efficiency_all.csv
  make_dummy_data_for_tests.py  тестові дані для перевірки конвеєра без gprMax (нефізичні; жодне число статті на них не отримано)
gprmax_tools/
  make_inputs.py          генерація .in: 6 ґрунтів × класи об'єктів
  inputs/*.in, *.json     вхідні файли gprMax усіх 312 сцен, якими отримано опублікований набір (вихідні .h5 не зберігаються)
  run_batch.py            запуск gprMax 4.x + злиття трас (паралельно, з продовженням)
  convert_to_npz.py       *_merged.h5 → data/synth/*.npz
  soil_table.py           фізичні величини ґрунтів (ε', ε'', σ, v, λ, загасання на 900 МГц з повної дебаївської проникності gprMax)
docs/
  REVIEW_RESPONSE.md      відповідь на зауваження рецензентів з посиланнями на результати
  PARAMETERS_SOURCES.md   обґрунтування параметрів мін і ґрунтів, джерела
results/                протоколи експериментів: логи кожного фолду, CSV, рисунки (results/figures)
  hybrid/               основні результати статті (усі системи, k-fold і LOSO)
  classify/             перший запуск (22.10.2026, лише системи на ознаках AE; *_d64 — вікно глибини 64);
                        збережено для повноти, числа трохи відрізняються від hybrid/ (там класифікатори ≥1000 кроків)
  real_anomaly*_d64*    вікно 64 обрано вручну після перегляду даних — чесна оцінка: real_depth_nested_*
```

## 1. Встановлення (Windows / Linux, Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # або /whl/cpu
```
Точні версії, з якими отримано результати: `requirements-lock.txt`. Усі скрипти приймають `--device cuda`.

gprMax — в окремому середовищі (gprMax 4.0.1, коміт `0d6dc47`; потрібен компілятор C, на Windows — MSVC Build Tools):
```powershell
py -3.12 -m venv .venv-gprmax
git clone https://github.com/gprMax/gprMax.git external\gprMax ; git -C external\gprMax checkout 0d6dc47
.\.venv-gprmax\Scripts\python.exe -m pip install colorama cython h5py humanize jinja2 matplotlib numpy numpy-stl pandas pillow psutil PyYAML scipy "setuptools>=64" terminaltables tqdm typing_extensions wheel
cd external\gprMax ; ..\..\.venv-gprmax\Scripts\python.exe -m pip install . --no-build-isolation ; cd ..\..
```

## 2. Дані
* **Синтетика:** архів `data/synth/*.npz` — на Zenodo: https://doi.org/10.5281/zenodo.25102830, або згенерувати заново
  (~2,6 год на 6-ядерному CPU):
  ```powershell
  .\.venv-gprmax\Scripts\python.exe gprmax_tools\make_inputs.py --per-class 10 --clean 12
  .\.venv-gprmax\Scripts\python.exe gprmax_tools\run_batch.py --jobs 4 --threads 3
  .\.venv-gprmax\Scripts\python.exe gprmax_tools\convert_to_npz.py --out data\synth
  .\.venv-gprmax\Scripts\python.exe gprmax_tools\soil_table.py --out results\soil_table.csv
  ```
* **Реальні дані** `20170621_deg0_HHVV.npy` (66 профілів × 170 відліків × 440 трас, мітка на рівні профілю:
  12 чистих / 54 з об'єктами) не перепубліковуються. Джерело — зйомка IDS Aladdin (2 ГГц, поляризації HH/VV, піщаний
  полігон, об'єкти на глибині 5–15 см) з роботи P. Bestagini, F. Lombardi, M. Lualdi, F. Picetti, S. Tubaro,
  *Landmine Detection Using Autoencoders on Multipolarization GPR Volumetric Data*, IEEE TGRS 59(1):182–195, 2021,
  doi:10.1109/TGRS.2020.2984951 (https://ieeexplore.ieee.org/document/9103952); код і частина даних авторів:
  https://github.com/polimi-ispl/landmine_detection_autoencoder. Покладіть файл у `data/`.
* Перевірка конвеєра без gprMax (аналог модульного тесту): `scripts/make_dummy_data_for_tests.py` створює нефізичні
  тестові B-scan у тому ж форматі `.npz`; `02_classify_mines.py` на них виводить попередження, а числа з них ніде не звітуються.

## 3. Відтворення результатів статті
```powershell
$py = ".\.venv\Scripts\python.exe"
# реальні дані: абляція передоброблення і вибір вікна глибини у вкладеній CV
& $py scripts\01_real_anomaly.py --device cuda --out results\real_anomaly.csv
& $py scripts\01_real_anomaly.py --device cuda --tvg-alpha 0 --out results\real_anomaly_notvg.csv
& $py scripts\07_real_depth_nested.py --device cuda --seeds 3
& $py scripts\07_real_depth_nested.py --device cuda --seeds 3 --tvg-alpha 0 --out results/real_depth_nested_notvg
# синтетика: усі системи, два протоколи
& $py scripts\02_classify_mines.py --synth data\synth --protocol kfold --folds 5 --seeds 3 --hybrid --device cuda --out results\hybrid\kfold
& $py scripts\02_classify_mines.py --synth data\synth --protocol loso --seeds 3 --hybrid --device cuda --out results\hybrid\loso
# статистика, криві навчання, чутливість, рисунки
& $py scripts\04_stats.py
& $py scripts\05_learning_curves.py --device cuda
& $py scripts\06_sensitivity.py --device cuda --seeds 2
& $py scripts\03_make_figures.py --classify results\hybrid\kfold --out results\figures\kfold
& $py scripts\08_eda_figures.py
& $py scripts\10_gate_calibration.py --device cuda --seeds 3
& $py scripts\09_paper_figures.py --lang ua ; & $py scripts\09_paper_figures.py --lang en
```
Час на RTX 4060 + Ryzen 5 5600: 02 — ~40 хв на протокол; 06 — кілька годин; 07 — ~1,5 год.

## 4. Основні результати
Повний розбір з інтервалами й тестами: `docs/REVIEW_RESPONSE.md`.

**Реальні дані, виявлення** (ROC-AUC на рівні профілю, AE A1):

| Передоброблення | ROC-AUC |
|---|---|
| TVG, уся глибина | 0,386 ± 0,019 |
| без TVG, уся глибина | 0,920 ± 0,009 |
| **TVG, вікно глибини обрано у вкладеній CV (48–64 відліки)** | **0,927 ± 0,011** |

**Синтетика, 5 класів** (macro-F1, mean ± σ за фолдами × 3 seeds; `results/hybrid/*_summary.csv`):

| Система | k-fold | LOSO | тип об'єкта (oracle F1), k-fold / LOSO |
|---|---|---|---|
| AE + KAN на ознаках AE | 0,818 ± 0,044 | 0,796 ± 0,079 | 0,868 / 0,859 |
| **AE → CNN+KAN** | **0,912 ± 0,049** | **0,870 ± 0,082** | **0,983 / 0,956** |
| AE → CNN+MLP | 0,901 ± 0,050 | 0,857 ± 0,082 | 0,969 / 0,939 |
| CNN наскрізна (без AE) | 0,985 ± 0,013 | 0,971 ± 0,022 | 0,984 / 0,967 |

* AE → CNN+KAN значуще краща за AE+KAN на ознаках автоенкодера (+0,095 / +0,073; p_Holm ≤ 0,012 обома тестами).
* Тип міни вона визначає так само точно, як наскрізна CNN (різниця oracle F1 не значуща).
* Перевага голови KAN над MLP після поправки на множинні порівняння не значуща (тенденція +0,011…0,017).
* 82–91 % помилок двоетапної системи дає гейт, і майже всі вони стосуються клатеру; міни AT/AP/BAP виявляються на 99–100 %.
* Чутливість (`results/sensitivity/summary.csv`): lr 1–5·10⁻³, партія 32–256, ширина KAN 8–32 змінюють macro-F1 у межах ±0,02;
  KAN погіршується при lr 5·10⁻⁴ і сітці G = 20 (0,87–0,88).
* На новому ґрунті гейт ранжує майже ідеально (AUC 0,98–1,00), але поріг треба калібрувати на цій ділянці.

Ефективність (1 патч, CPU, 1 потік; `results/hybrid/kfold_efficiency.csv`): AE 55,8 тис. параметрів / 68,7 MFLOPs;
CNN+KAN (2-й етап) 75,9 тис. / 34,1 MFLOPs; наскрізна CNN 60,9 тис. / 34,1 MFLOPs.

## 4a. Відповідність таблиць і рисунків статті файлам результатів

| У статті | Файл(и) | Скрипт |
|---|---|---|
| Табл. 1 (параметри ґрунтів) | `results/soil_table.csv`, `gprkan/config.py` (SOILS) | `gprmax_tools/soil_table.py` |
| Табл. 2 (ROC-AUC, реальні дані; протокол А — 01, Б — 07) | `results/real_anomaly*_summary.csv`, `results/real_depth_nested_summary.csv`, `results/real_depth_nested_notvg_summary.csv` | 01, 07 |
| Табл. 3 (macro-F1 усіх систем) | `results/hybrid/{kfold,loso}_summary.csv` (усі прогони — `*_rows.csv`) | 02 |
| Вартість обчислень (абзац «Вартість обчислень») | `results/efficiency_all.csv` | 11 |
| Табл. 4 (парні порівняння) | `results/stats/comparisons.csv`, `summary_ci.csv` | 04 |
| Табл. 4, перевірка з усередненням ініціалізацій у фолді | `results/stats/comparisons_foldmean.csv` (`04_stats.py --fold-mean`) | 04 |
| Табл. 5 (за ґрунтами) | `results/hybrid/{kfold,loso}_by_soil_summary.csv` | 02 |
| Вартість обчислень | `results/hybrid/kfold_efficiency.csv` | 02 |
| Рис. 2 (приклади B-scan) | `data/synth/*.npz` | 09 |
| Рис. 3 (реальні дані, вікно глибини) | `results/real_depth_nested_auc.csv`, `real_depth_nested_selection.csv` | 07, 09 |
| Рис. 4 (криві навчання) | `results/curves/learning_curves.csv` | 05, 09 |
| Рис. 5 (чутливість) | `results/sensitivity/summary.csv` | 06, 09 |
| Рис. 6, 7 (матриці помилок, причини помилок) | `results/hybrid/*_confusion_*.csv`, `loso_rows.csv`, `loso_by_soil_summary.csv` | 02, 09 |
| Рис. 8 (шкала A(x), калібрування порога) | `results/gate_calibration/{rows,summary,scores}.csv` | 10, 09 |

Рисунки статті: `results/figures/paper_ua/`, `results/figures/paper_en/`.

## 5. Важливі деталі реалізації
* `train_ae(min_steps=3000)`: AE ~500 кроків перебуває на плато x̂ ≈ 0 (криві навчання), тому навчання — за кількістю
  кроків, а не епох. `train_classifier(min_steps=1000)` — те саме правило для всіх класифікаторів.
* `02_classify_mines.py --ae-cache DIR` повторно використовує навчені AE (вони не залежать від гіперпараметрів
  класифікатора); результати ідентичні, з точністю до недетермінізму cuDNN.
* Фолди k-fold групуються за B-scan (патчі однієї сцени не розділяються), стратифікуються за класом × ґрунтом.
* Реальні дані: фолди 07 — суцільні блоки ліній зйомки (сусідні лінії через 1,6 см сильно скорельовані).

## 6. Обмеження
2-D (TMz) модель; AP відповідає PMN-4, BAP — умовна модель (`docs/PARAMETERS_SOURCES.md`); модель Пеплінскі чинна до
1,3 ГГц при спектрі імпульсу до ~2,5 ГГц; сітка 4 мм — 6–8 клітинок на довжину хвилі на 2,5 ГГц у вологих ґрунтах (≥17 на 900 МГц); реальні
дані — один ґрунт, 12 чистих профілів, мітки на рівні профілю. Розкид за фолдами не незалежний — див. тест Надо–Бенджіо.

## Ліцензія та цитування
MIT (`LICENSE`). Як цитувати: `CITATION.cff`.

* Код (архів Zenodo): https://doi.org/10.5281/zenodo.25102534
* Синтетичний датасет gprMax: https://doi.org/10.5281/zenodo.25102830
