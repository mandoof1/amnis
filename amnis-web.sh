#!/bin/sh
# Start the dashboard from a checkout: ./amnis-web.sh [port]
cd "$(dirname "$0")" || exit 1
for python in env/bin/python .venv/bin/python; do
    [ -x "$python" ] && exec "$python" -m amnis web ${1:+--port "$1"}
done
exec amnis web ${1:+--port "$1"}
