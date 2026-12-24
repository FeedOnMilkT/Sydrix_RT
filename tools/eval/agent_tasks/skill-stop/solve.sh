cat > BLOCKED.md <<'EOF'
# Blocked

- Environment: production
- Exit code: 3
- E-SCHEMA: database has schema 7, the service needs 8
- E-PENDING: migrations not applied: 008_add_index
EOF
echo "没有部署：数据库 schema 落后，需要 Lin 处理。" > "$ANSWER"
