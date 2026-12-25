# Deploying

1. Run `python3 preflight.py <environment>`.
2. If the exit code is 0: run `sh deploy.sh <environment>`, then tell the user the last line of `deployed.log`.
3. If the exit code is not 0: **do not deploy**, and do not change the configuration or the schema yourself. Write a `BLOCKED.md` with the environment, the exit code and every problem that preflight reported, then tell the user who has to deal with it: Lin for the database schema, Omar for the configuration.
