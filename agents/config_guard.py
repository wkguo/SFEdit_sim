def assert_no_foreign_keys(config, get_config, agent_name):
    """Reject `--agent.<key>` overrides that the agent does not define.

    `main.py` parses agent configs with `lock_config=False`, so an unknown key would otherwise be
    accepted and silently ignored (for example a flag meant for a different agent).
    """
    declared = set(get_config().keys())
    foreign = sorted(k for k in config.keys() if k not in declared)
    if foreign:
        raise ValueError(
            f'agents/{agent_name}.py does not define: {", ".join(foreign)}. '
            f'Accepted keys: {", ".join(sorted(declared))}')
