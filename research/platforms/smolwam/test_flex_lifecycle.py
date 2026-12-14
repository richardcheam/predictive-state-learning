import copy
from datetime import datetime, timezone

import pytest

from flex_lifecycle import verified_epoch


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def test_bounded_relative_deadline_and_failure_gates():
    run = "psl-branch-flex-fixture"
    zone = "us-central1-b"
    subnet = "psl-p1-iowa"
    options = dict(run=run, zone=zone, subnet=subnet, model="FLEX_START", seconds=2640, now=5030)
    md = {"enable-oslogin": "TRUE", "block-project-ssh-keys": "TRUE", "serial-port-enable": "FALSE",
          "psl-mode": "branching", "psl-lifecycle": "allocation-relative", "psl-run": run}
    vm = dict(status="RUNNING", name=run, zone=f"zones/{zone}", machineType="machines/g2-standard-4",
        scheduling=dict(provisioningModel="FLEX_START", instanceTerminationAction="DELETE",
                        onHostMaintenance="TERMINATE", automaticRestart=False,
                        maxRunDuration={"seconds": "2640"}), lastStartTimestamp=stamp(5000),
        creationTimestamp=stamp(4100), terminationTimestamp=stamp(7640),
        disks=[dict(boot=True, autoDelete=True, diskSizeGb="100")],
        networkInterfaces=[dict(subnetwork=f"networks/{subnet}", network="networks/psl-p1-vpc")],
        serviceAccounts=[dict(email="psl-worker@predictive-state-learning.iam.gserviceaccount.com")],
        metadata=dict(items=[dict(key=k, value=v) for k, v in md.items()]))
    assert verified_epoch(vm, **options) == 7640
    for changes in (dict(status="PENDING"), dict(terminationTimestamp=stamp(7680)),
                    dict(lastStartTimestamp=stamp(4000)), dict(deletionProtection=True)):
        with pytest.raises(ValueError):
            verified_epoch(dict(vm, **changes), **options)
    bad = copy.deepcopy(vm)
    bad["networkInterfaces"][0]["accessConfigs"] = [{}]
    with pytest.raises(ValueError):
        verified_epoch(bad, **options)

    g4_options = dict(options, machine_type="g4-standard-6")
    g4 = dict(vm, machineType="machines/g4-standard-6")
    with pytest.raises(ValueError):
        verified_epoch(g4, **g4_options)
    g4["metadata"] = {"items": vm["metadata"]["items"] + [{"key": "psl-host-profile", "value": "g4-fractional"}]}
    assert verified_epoch(g4, **g4_options) == 7640

    nested = copy.deepcopy(g4)
    del nested["terminationTimestamp"]
    nested["resourceStatus"] = {"scheduling": {"terminationTimestamp": stamp(7634)}}
    assert verified_epoch(nested, **g4_options) == 7634
    nested["terminationTimestamp"] = stamp(7640)
    with pytest.raises(ValueError, match="Conflicting"):
        verified_epoch(nested, **g4_options)
