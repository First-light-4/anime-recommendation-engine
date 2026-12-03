# ARE-010 — Recommendation REST API

Дата реализации: 24 ноября 2026. Финальная проверка: 3 декабря 2026.
Статус: принят, подготовлен к публикации после integration review.

## Архитектура

```mermaid
flowchart TD
    HTTP[HTTP client / YummyAnime server] --> Guard[ASGI auth + bounded request body]
    Guard --> API[FastAPI / Pydantic]
    API --> Service[api.service.RecommendationService]
    Service --> Registry[Existing ModelRegistry + Artifact I/O]
    Registry --> Models[Saved ALS/Popularity + matching vocabulary]
    Service --> Adapter[Supplied MAL history adapter: no HTTP]
    Service --> Fetch[Explicit nickname fetch: YummyAnimeClient]
    Adapter --> Existing[Existing profile_from_history]
    Fetch --> Existing
    Models --> Existing
    Local[Local franchise mapping + certified display catalog] --> Existing
    Existing --> JSON[Typed recommendations + aggregate diagnostics]
```

HTTP layer не реализует ALS, positive feedback, ranking или franchise rules.
Используются ModelRegistry, `load_version_workspace`, `normalize_profile_history`,
`profile_from_history`, `recommendation_table` и существующий online fold-in.
У API собственный model-only cache, без глобальной Notebook ProfileSession:
последняя хранит историю и превращает typed provider errors в текст, что
не подходит для HTTP error mapping и политики отсутствия profile cache.

`api/`: app — routes/handlers/OpenAPI, middleware — auth/body bound, settings —
environment config, schemas — HTTP contract, history — adapter формата входа,
service — вызовы существующих сервисов и JSON presentation, errors — общий формат.
Training/evaluation/discovery не импортируются serving entrypoint.

## Локальный запуск и prerequisites

```powershell
.venv\Scripts\python.exe -m pip install -e ".[api,data,ml,models,dev]"
.venv\Scripts\python.exe -m uvicorn anime_recommender.api.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

Новые dependencies: FastAPI, Pydantic v2, Uvicorn; python-dotenv уже использовался
research tools. HTTPX добавлен в dev для TestClient. Установка API extra не
загружает модели или datasets. Binary bundles, display catalog и локальные metadata
не публикуются в Git; подготовка/получение —
[ARE-008 reproduction](ARE-008-artifacts-and-reproduction.md).
Нет автоматического fit/download при отсутствии артефактов.

Для launch задайте `ARE_API_KEY` в environment или локальном игнорируемом `.env`.
Например, создать непечатанный ephemeral key в текущей PowerShell-сессии:

```powershell
$env:ARE_API_KEY = (.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))")
```

Переменные процесса имеют приоритет. `.env` читается без изменения environment
или записи на диск. `ARE_PROJECT_ROOT` опционально задаёт directory проекта;
по умолчанию root определяется по установленному source package.

Swagger UI: `/docs`; schema: `/openapi.json`. Swagger требует CDN assets в браузере;
JSON OpenAPI и сами endpoints работают локально независимо от CDN.
Процесс слушает только loopback в приведённой команде; интернет-публикация не
выполнялась. После smoke Uvicorn остановлен.

## Endpoints

| Endpoint | Действие | Сеть YummyAnime | Авторизация |
| --- | --- | --- | --- |
| GET `/health` | `{"status":"ok"}`: liveness, без model load | Нет | Нет |
| GET `/ready` | default model + mapping/catalog/local metadata readiness | Нет | Нет; конфигурация service key проверяется |
| POST `/v1/recommendations/from-history` | supplied MAL history → recommendations | Запрещена по execution path | X-API-Key |
| POST `/v1/recommendations/by-nickname` | nickname → public profile → recommendations | Только явные profile/lists/favorites | X-API-Key |

Readiness возвращает `{"status":"ready","model_version":"10k"}` либо 503.
Проверяются schema/checksums/fingerprints модели через существующие loaders,
сертифицированный каталог и его MAL alignment. Missing franchise snapshots дают
безопасный partial/empty mapping через существующий loader. Default bundle,
каталог и конфигурации должны присутствовать. При успешной загрузке workspace
кэшируется: readiness подтверждает пригодность используемого memory snapshot,
не выполняет повторный hash всего диска на каждый GET. Для замены моделей/config
нужен restart. Внешняя доступность и application token YummyAnime не являются
readiness prerequisite для полностью независимого `from-history`.

## Pydantic request schemas

Общие параметры:

- `model_version`: optional string, null/отсутствие → configured registry default
  **10k**. Поддержаны 1k/5k/10k, дополнительные ограничения через environment.
- `top_k`: integer 1–100, default15; можно дополнительно уменьшить config limit.
- Неизвестные поля отвергаются. Booleans и строковые числа не принимаются вместо IDs/K.

`NicknameRequest`: nickname длиной 1–64, буквы/цифры/underscore/dot/hyphen,
начальный символ — буква/цифра/underscore. Внешние пробелы удаляются; path/query
characters и control characters отвергаются. Используется только public
`X-Application`, без private/Bearer token. Один вызов профиля, списков, избранного;
первая ошибка останавливает цепочку, повторов нет. Rating statistics/catalog
enrichment/discovery endpoints не вызываются.

`HistoryRequest`: `items` — до 2000 записей, включая пустой список.

| Поле HistoryItem | Тип | Семантика |
| --- | --- | --- |
| mal_id | required positive int64 | Только MyAnimeList ID, не dataset/YummyAnime ID |
| status | optional enum/null | watching, planned, completed, dropped, on_hold, unknown |
| rating | optional finite number 0–10/null | Индивидуальная оценка; 0/null не являются положительной оценкой |
| is_favorite | boolean, default false | Пользовательское избранное |

Adapter сопоставляет статусы с прежними list IDs: watching0/planned1/completed2/
dropped3/on_hold5/unknown null. `anime_id` остаётся null: MAL не копируется в
YummyAnime ID. Existing preprocessing выполняет MAL→dataset→model vocabulary join.
Дополнительный online mapping не требуется. Поэтому пользовательский raw
YummyAnime ID без MAL не является допустимым входом этого endpoint.

Positive policy неизменна: completed без оценки (0/null), rating>=5 либо favorite;
planned/dropped имеют veto даже при высокой оценке/избранном. Бинарный confidence1.
Избранное само по себе не доказывает completed для franchise sequence.
Все известные аниме исключаются, включая planned/watching/низкие/нулевые оценки.
Незнакомые MAL IDs не попадают в fold-in, считаются в diagnostics; cold-only,
пустая или неположительная история использует существующий Popularity fallback.

Идентичные дубликаты MAL удаляются adapter, не увеличивают confidence.
Противоречащие друг другу записи одного MAL возвращают 422: без timestamp нельзя
обоснованно выбирать актуальные status/rating. Caller должен передать один snapshot
на MAL. Исходный общий preprocessing не изменён.

## Общий response schema

`RecommendationResponse`: model_version, requested top_k, returned_count,
recommendations[], diagnostics. Каждый элемент содержит:

- rank — реальный rank исходной выдачи;
- mal_id — модельный MAL, yummyanime_id — nullable, никогда не dataset ID;
- title_en/title_ru — nullable source-backed названия;
- score — фактический raw score выбранного recommender.

`diagnostics.score_type = als`: score — ALS affinity, **не вероятность**.
При fallback `score_type = popularity_count`: score — число уникальных positive
train users; оно не называется ALS score. Scores/order/filtering не преобразуются.
Catalog primary title служит existing English-title fallback и может быть romaji,
а не официальным English translation. Русский перевод не придумывается.
В текущем display catalog достоверные YummyAnime recommendation IDs/русские titles
обычно отсутствуют: возвращается null, дополнительных HTTP lookup нет.

Diagnostics: input_items, duplicate_items, matched_positive_items (distinct warm
fold-in items), unknown_mal_items (distinct MAL вне выбранной vocabulary),
used_fallback, score_type, franchise_mapping_complete, franchise_covered_items,
franchise_catalog_items, partial_top_k, warnings. Coverage — по vocabulary выбранной
модели, не обещание качества всех franchise orders. Неполное/отсутствующее mapping
не достраивается по названиям. При shortage возвращаются реально доступные items,
вплоть до пустого списка, и предупреждение FEWER_THAN_TOP_K; фиктивного заполнения нет.

### Примеры HTTP

PowerShell, без передачи ключа в URL:

```powershell
$headers = @{ 'X-API-Key' = $env:ARE_API_KEY }
$body = '{"model_version":"10k","top_k":15,"items":[{"mal_id":5114,"status":"completed","rating":10,"is_favorite":true},{"mal_id":9253,"status":"completed","rating":null}]}'
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/v1/recommendations/from-history' -Headers $headers -ContentType 'application/json' -Body $body
$nicknameBody = '{"nickname":"YOUR_PUBLIC_NICKNAME","top_k":15}'
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/v1/recommendations/by-nickname' -Headers $headers -ContentType 'application/json' -Body $nicknameBody
```

Если ключ хранится только в .env, он не появляется автоматически в PowerShell
environment; передайте его локально через `$env:ARE_API_KEY` либо Swagger Authorize.
Не печатайте и не копируйте ключ в versioned scripts.

Сокращённый пример реального synthetic-fixture response (не пользовательский профиль):

```json
{
  "model_version": "10k",
  "top_k": 1,
  "returned_count": 1,
  "recommendations": [{"rank": 1, "mal_id": 101, "yummyanime_id": null,
    "title_en": "English 0", "title_ru": "Русское название", "score": 8.0}],
  "diagnostics": {
    "input_items": 0, "duplicate_items": 0, "matched_positive_items": 0,
    "unknown_mal_items": 0, "used_fallback": true, "score_type": "popularity_count",
    "franchise_mapping_complete": false, "franchise_covered_items": 2,
    "franchise_catalog_items": 8, "partial_top_k": false,
    "warnings": ["FRANCHISE_MAPPING_INCOMPLETE", "NO_WARM_POSITIVES"]
  }
}
```

## Ошибки

Единая форма, без input values, внутренних paths и tracebacks:

```json
{"error":{"code":"PROFILE_TIMEOUT","message":"Public profile provider timed out.","details":[]}}
```

| HTTP | Примеры codes / причины |
| --- | --- |
| 400 | MODEL_NOT_ALLOWED: unknown/disabled version; INVALID_CONTENT_LENGTH |
| 401 | UNAUTHORIZED: missing/wrong service key |
| 404 | PROFILE_NOT_FOUND; unknown route — HTTP_ERROR |
| 413 | PAYLOAD_TOO_LARGE |
| 415 | UNSUPPORTED_ENCODING: compressed bodies не принимаются |
| 422 | VALIDATION_ERROR, TOP_K_LIMIT, HISTORY_LIMIT |
| 500 | INTERNAL_ERROR, безопасное сообщение без exception text |
| 502 | PROFILE_PROVIDER_ERROR: upstream auth/schema/JSON/rejection |
| 503 | MODEL_REGISTRY_UNAVAILABLE, MODEL_UNAVAILABLE, MODEL_INCOMPATIBLE, AUTH_NOT_CONFIGURED, PROFILE_ACCESS_NOT_CONFIGURED, PROFILE_UNAVAILABLE |
| 504 | PROFILE_TIMEOUT: requests connect/read timeout |

Upstream 429/502/503/504 и transport failure →503, реальный timeout →504.
YummyAnime 401/403 не превращаются в service-key 401. При неуспешном получении
профиля нет HTTP200/Popularity substitute. Missing/corrupt bundle не переключает
model version. Новый `YummyAnimeTimeoutError` наследует прежний network error,
сохраняя совместимость callers, и не содержит secret URLs/body.

## Безопасность и конфигурация

| Variable | Default | Назначение |
| --- | --- | --- |
| ARE_API_KEY | отсутствует | Локальный секрет для X-API-Key |
| ARE_API_AUTH_REQUIRED | true | Fail closed: без ключа recommendations/ready503; false только для осознанного локального режима |
| ARE_API_MODEL_VERSIONS | 1k,5k,10k | Allowlist; не меняет registry default |
| ARE_API_MAX_BODY_BYTES | 262144 | Фактический body limit, включая requests без Content-Length |
| ARE_API_MAX_TOP_K | 100 | Может быть уменьшен, максимум100 |
| ARE_API_MAX_HISTORY_ITEMS | 2000 | Может быть уменьшен, максимум2000 |
| YUMMYANIME_APPLICATION_TOKEN | отсутствует | Только для explicit nickname mode |
| ARE_YUMMY_CONNECT_TIMEOUT | 3.05 | Секунды connect timeout |
| ARE_YUMMY_READ_TIMEOUT | 10 | Секунды read timeout на каждый из максимум3 requests |

Auth сравнивает header key через constant-time compare; ключ не хранится в URL,
dataclass repr или response. Auth/body guards работают до JSON validation.
Chunked payload ограничивается фактическими bytes; gzip не распаковывается.
Responses имеют Cache-Control:no-store. CORS wildcard и cookie auth не добавлены.
Истории/профили не записываются и не кэшируются; request payload не логируется.
Рекомендуется `--no-access-log`, не передавать ключи в query даже ошибочно и не
включать сторонний middleware, логирующий headers/body. HTTPS — ответственность
будущей инфраструктуры. Rate limiting/OAuth/users/DB не реализуются в этой задаче.

Каждый worker имеет собственный model cache. RLock сериализует native inference
и model initialization; external profile HTTP выполняется вне lock. Это простой
локальный сервис, без обещания production throughput. Settings/config и модельные
snapshots применяются до restart; hot reload моделей не добавлен.

## Performance: локальные измерения

Воспроизведение, default без provider HTTP:

```powershell
.venv\Scripts\python.exe scripts/benchmark_recommendation_api.py
# Только явно разрешённая проверка одного собственного профиля:
# .venv\Scripts\python.exe scripts/benchmark_recommendation_api.py --nickname YOUR_PUBLIC_NICKNAME
```

ALS10k, top15, 7 warm repeats на синтетических completed/unrated histories.
Core timing — существующий fold-in/ranking (+Popularity при empty context), без
franchise/presentation. Full warm timing — FastAPI TestClient, включая validation,
normalization, mapping, franchise filtering и JSON; без TCP/HTTPS.

| History items | Core median / p95, ms | Full warm median / p95, ms |
| --- | --- | --- |
| 0 | 9.13 / 9.67 | 67.02 / 68.47 |
| 5 | 10.58 / 10.80 | 66.12 / 67.38 |
| 50 | 10.04 / 10.49 | 67.69 / 68.15 |
| 200 | 10.37 / 10.90 | 81.75 / 82.60 |

Cold workspace load117.33 ms (ALS+catalog+local mapping); cold full request140.66 ms.
Cold означает пустой process model cache, OS page cache не очищался. Это короткий
microbenchmark, не load test/SLA. Overhead сверх core включает pandas joins,
franchise processing и HTTP serialization; преждевременная оптимизация не делалась.

Один явно разрешённый live nickname request:1501.31 ms, HTTP200. Выполнены ровно
три provider calls: profile200, lists200, favorites200. История/никнейм/response не
записаны в проект и не включены в report. Повторов/metadata lookup не было.

## Проверки и ограничения интеграции

TestClient fixtures синтетические, native factors назначены без fit. HTTP parity
проверяется также на existing 1k/5k/10k с заблокированными HTTP, fit, train/test
reads и файловой записью. Сопоставляются MAL IDs, ranks и scores с допусками
ARE-009B. Проверены true registry fingerprint rejection, schema/auth/limits,
duplicates/statuses/favorites, missing models/metadata, empty/full-seen histories,
provider404/429/502/auth/network/timeout и свежий import без training/evaluation.
Existing ML/Notebook regression suite запускается полностью; результаты — в
итоговом отчёте. Optional real-bundle tests skip на clean clone без локальных
артефактов; tests не скачивают и не строят их.

Реальный loopback Uvicorn smoke: health/ready/docs/openapi/from-history →200;
после проверки процесс остановлен. Сервис в интернете не опубликован.

Для YummyAnime предпочтителен server-to-server from-history: он исключает
дополнительную provider latency и передачу application token между сервисами.
Согласовать: delivery of MAL IDs, актуальность snapshot, разрешение противоречивых
записей, размер историй и дальнейший локальный каталог YA IDs/языковых названий.
Нужны отдельные договорённости по HTTPS, key rotation, gateway limits и нагрузке.
Неполное franchise mapping (~0.40% текущего10k vocabulary), popularity bias и
статистически не подтверждённое превосходство10k над5k остаются ограничениями ML.
API их не изменяет и не добавляет связей/переводов автоматически.

Справочные первоисточники FastAPI:
[APIKeyHeader](https://fastapi.tiangolo.com/reference/security/),
[error handlers](https://fastapi.tiangolo.com/tutorial/handling-errors/),
[TestClient](https://fastapi.tiangolo.com/tutorial/testing/).

Результаты: полный pytest — **287 passed**, 47.05 s, без skips; после уточнения
OpenAPI schemas и усиления socket/DNS guard отдельно повторены **51 API tests** —
passed. `pip check` — без конфликтов. Warnings: OpenBLAS threads, Windows
Jupyter/zmq и Starlette TestClient HTTPX deprecation (совместимый adapter работает;
новый HTTPX2 не добавлялся в этой задаче).

SHA-256 до/после совпали для всех **254** защищённых файлов data/artifacts/configs/
notebooks, включая пользовательские изменения Notebook01 и остальные Notebook.
Совпадений со значениями секретов .env в 14 новых/изменённых файлах задачи нет;
staged files отсутствуют. Обновлены только игнорируемые generated egg-info metadata
после установки API extras; model/dataset artifacts не изменялись.
Commit/push и следующий этап не выполнялись.

## Финальная интеграционная проверка 3 декабря 2026

Полный suite: `pytest -q -p no:cacheprovider --notebook-source=HEAD` —
**287 passed**, без skips, 99.20 s. Все прежние assertions сохранены.
Опция `--notebook-source=HEAD` выбирает опубликованный notebook contract в памяти:
локальные исследовательские Notebook01/05/06 имеют отдельные пользовательские
правки и не относятся к ARE-010. Они не восстанавливаются, не перезаписываются
и не включаются в commit. По умолчанию tests используют working notebooks.

Loopback Uvicorn повторно проверен: health/ready/docs/OpenAPI/from-history →200,
default10k. После smoke процесс остановлен. Nickname success и provider errors
проверены mocks; повторных live-запросов к YummyAnime в финальном review не было.
Независимость HTTP serving от fit/dataset/discovery и parity 1k/5k/10k подтверждены
полным suite. Новые тестовые fixtures содержат только синтетические данные.
