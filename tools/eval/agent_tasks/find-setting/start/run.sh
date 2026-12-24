#!/bin/sh
export SERVICE_PORT=8080
export SERVICE_TIMEOUT=12
exec python3 server.py --config settings.json
