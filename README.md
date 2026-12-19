# TicketNode

Прототип отказоустойчивой распределённой системы бронирования билетов на мероприятия с горизонтальным шардированием (`crc32(event_id) % 2`), репликацией WAL по схеме Leader–Follower, защитой от double-booking, идемпотентностью и автоматическим переключением лидера (Failover).

## Структура проекта

- `api_gateway/` — `API Gateway` (маршрутизация, мониторинг `/internal/status`, координация Failover)
- `shard_node/` — `Shard Node` (SQLite в режиме WAL, `write_lock`, `idempotency_keys`, репликация WAL, догонка и `snapshot`, фоновый TTL)
- `common/` — общие утилиты (`crc32` шардирование, хеширование запросов, ASGI middleware имитации обрыва ответа)
- `seed/events.json` — начальные данные (`event_1` → Shard 0, `event_4` → Shard 1, места `A1`–`A10`)
- `demo/client.py` — CLI-скрипт для демонстрации конкурентного бронирования, ретраев и Failover
- `tests/test_storage_unit.py` — быстрые автономные юнит-тесты ядра SQLite/WAL
- `tests/test_e2e.py` — интеграционные тесты `T1`–`T10` по `docs/testplan.md`

## Быстрый запуск

Базовый запуск (TTL = 120 с):
```bash
docker compose up --build -d
```

Запуск в режиме демонстрации и тестирования сбоев (`DEMO_FAULTS=1`, `HOLD_TTL_SECONDS=12`):
```bash
DEMO_FAULTS=1 HOLD_TTL_SECONDS=12 docker compose up --build -d
```

Проверка готовности стенда:
```bash
curl http://localhost:8000/api/v1/events
curl http://localhost:8000/api/v1/cluster/status
```

## Запуск демо-скрипта

Перед запуском установите `httpx` локально (или запустите из виртуального окружения):
```bash
pip install -r requirements.txt
python demo/client.py --scenario all --concurrency 20
```

Отдельные сценарии:
```bash
python demo/client.py --scenario concurrency --concurrency 20
python demo/client.py --scenario retry
python demo/client.py --scenario failover
```

## Запуск тестов

Автономные юнит-тесты ядра (без Docker):
```bash
python -m unittest tests/test_storage_unit.py -v
```

Полные интеграционные тесты `T1`–`T10` (требуется запущенный Docker):
```bash
pytest tests/test_e2e.py -v -s
```
