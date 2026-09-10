"""Evidence-gated repair slots; never extend the global experiment/token budget."""


def needs_repair(job):
    if job.get('status') != 'completed':
        return False
    diagnostics = (job.get('result') or {}).get('diagnostics') or {}
    for name in ('train', 'validate'):
        surface = diagnostics.get(name) or {}
        if (surface.get('boundary_summary') or {}).get('failed_case_count', 0) > 0:
            return True
        if ((surface.get('diagnostics') or {}).get('all') or {}).get('negative_prediction_count', 0) > 0:
            return True
    return False


def repair_available(run, jobs):
    config = run['config']
    return (bool(jobs) and needs_repair(jobs[-1])
            and len(jobs) < config['max_experiments_per_track'] + config.get('repair_experiments_per_track', 2)
            and run['experiments_reserved'] < config['max_experiments'])


def qualifies_for_repair(run, jobs, proposal):
    if not repair_available(run, jobs) or not proposal:
        return False
    parent = jobs[-1]
    return (proposal.get('purpose') == 'refine' and bool(proposal.get('finding_ids'))
            and parent['id'] in proposal.get('parent_job_ids', [])
            and proposal.get('experiment_fingerprint') != parent.get('experiment_fingerprint'))
