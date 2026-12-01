#!/bin/bash
set -e

# Check if AGENT_TYPE is set
if [ -z "$AGENT_TYPE" ]; then
    echo "[ERROR] AGENT_TYPE environment variable is not set"
    exit 1
fi

echo "[INFO] Starting agent container for type: $AGENT_TYPE"

# Agent requirements are installed at build time (see the Dockerfile's REQUIREMENTS_SET
# build arg), so nothing is installed here. Each image only has one requirements set, so
# refuse to start an agent type that needs a different one.
# When adding an agent type, add it to the case below.
case "$AGENT_TYPE" in
    autoencoder|contextual_autoencoder) REQUIRED_SET=ae ;;
    rl_control)                         REQUIRED_SET=rl_control ;;
    *)
        echo "[ERROR] Unknown AGENT_TYPE='${AGENT_TYPE}': add it to the requirements-set mapping in entrypoint.sh"
        exit 1
        ;;
esac
if [ "$REQUIRED_SET" != "$BUILT_REQUIREMENTS_SET" ]; then
    echo "[ERROR] AGENT_TYPE='${AGENT_TYPE}' needs requirements set '${REQUIRED_SET}', but this image was built with '${BUILT_REQUIREMENTS_SET}'"
    echo "[ERROR] Set build.args.REQUIREMENTS_SET=${REQUIRED_SET} for this service in docker-compose.yml, then rebuild"
    exit 1
fi

echo "[INFO] Starting MySQL..."
service mysql start

echo "[INFO] Waiting for MySQL to be ready..."
until mysqladmin ping -h localhost --silent; do
    sleep 1
done

echo "[INFO] Fixing root authentication..."
mysql -u root -p"$MYSQL_ROOT_PASSWORD" -e \
  "ALTER USER 'root'@'localhost' IDENTIFIED WITH mysql_native_password BY '$MYSQL_ROOT_PASSWORD'; FLUSH PRIVILEGES;"

if [ -f /docker-entrypoint-initdb.d/init.sql ]; then
    echo "[INFO] Running init.sql..."
    mysql -u root -p"$MYSQL_ROOT_PASSWORD" < /docker-entrypoint-initdb.d/init.sql
fi

echo "[INFO] Running ${AGENT_TYPE} Agent..."
exec python3 -m "smocs.agents.${AGENT_TYPE}_agent" --agent_config "$AGENT_CONFIG"