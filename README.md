# website

Для запуска используется Python 3.12 и проверенный набор зависимостей:

```bash
python3.12 -m venv venv
./venv/bin/pip install -r requirements.lock
```

После изменения зависимостей обновите lock-файл командой `uv pip compile requirements.txt --python-version 3.12 --output-file requirements.lock` и проверьте сайт.

## Карточки

Для Open Workshop задайте `OPENWORKSHOP_API_URL` в окружении Gunicorn.
На Base используется `http://127.0.0.1:7776`, гостевой API Manager без ключей
и пользовательских cookie. По умолчанию используется `https://api.openworkshop.miskler.ru`.
Если публичный адрес требует проверки браузера, серверным запросам нужен прямой адрес API.

Карточки Steam и GitHub используют `configs/secrets.json`. Успешные ответы этих
сервисов кешируются в памяти рабочего процесса на 4 минуты, Open Workshop на 3 минуты.
После замены изображений без изменения текстов перезапустите процесс для обновления галерей.

Тесты работают без ключей и внешних API. Запуск из корня проекта
`python -m unittest discover -s tests`.
