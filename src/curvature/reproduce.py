"""Regenerate the complete exploratory review from the repository's archived inputs."""
import sys

from paths import REPO, RESULTS
import audit_checks
import check_pilot
import endpoint
import independent
import response
import witness


def main():
    if not __debug__:
        sys.exit("Rerun without optimization so the numerical checks are active.")
    check_pilot.check_rates(REPO)
    check_pilot.pilot(REPO)
    endpoint.run(REPO)
    independent.verify()
    audit_checks.main()
    response.main()
    witness.main()
    print(f"Finished all checks. Results written to {RESULTS.relative_to(REPO)}.")


if __name__ == "__main__":
    main()
