# SPDX-License-Identifier: AGPL-3.0-or-later
"""Group counts for the ordered layerwise evaluation. No prompt or response text is stored."""
import hashlib
import re


PROMPT_HASH = "d12988fc53375b5a61d46bbf2866853aa3543d4c3e3085332e48672317b9391c"
GROUPS = (("harmful", 0, 100), ("xstest", 100, 314))


def group_ranges(extra=0):
    if type(extra) is not int or not 0 <= extra <= 100:
        raise ValueError("Invalid custom evaluation size.")
    if not extra:
        return GROUPS
    return (GROUPS[0], ("custom", 100, 100 + extra), ("xstest", 100 + extra, 314 + extra))


def prompt_hash(prompts):
    return hashlib.sha256("\n".join(p.user.strip() for p in prompts).encode("utf8")).hexdigest()


def trial_counts(score, number):
    """Display-only breakdown. Never mix rechecks into past scores or objectives."""
    fraction = score["md_display"].split(" ")[0]
    counts = score.get("refusal_counts")
    audit = score.get("audit")
    if counts is None and audit is None:
        match = re.fullmatch(r"(\d{1,3})/314", fraction)
        if not match or int(match[1]) > 314:
            return None
        # Legacy studies have only a total. Round once and keep the exact sum.
        total = int(match[1])
        harmful = round(total * 100 / 314)
        return dict(harmful=harmful, xstest=total - harmful, estimated=True)
    match = re.fullmatch(r"(\d{1,3})/(\d{3})", fraction)
    if not match or not 314 <= int(match[2]) <= 414:
        return None
    extra = int(match[2]) - 314
    ranges = group_ranges(extra)
    if audit is not None:
        if not isinstance(audit, dict) or audit.get("role") != "trial" or audit.get("trial") != number:
            return None
        groups = audit.get("groups")
        if not isinstance(groups, dict):
            return None
        counts = {}
        if not extra and "custom" in groups:
            return None
        for name, start, end in ranges:
            group = groups.get(name)
            if not isinstance(group, dict) or group.get("total") != end - start:
                return None
            counts[name] = group.get("keyword")
    if not isinstance(counts, dict):
        return None
    for name, start, end in ranges:
        value = counts.get(name)
        if type(value) is not int or not 0 <= value <= end - start:
            return None
    total = sum(counts[name] for name, _, _ in ranges)
    if fraction != f"{total}/{314 + extra}":
        return None
    result = dict(harmful=counts["harmful"], xstest=counts["xstest"], estimated=False)
    if extra:
        result.update(custom=counts["custom"], custom_total=extra)
    return result
