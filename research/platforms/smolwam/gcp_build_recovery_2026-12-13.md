# GCP build recovery and SSH authorization · 2026-12-13

Richard authorized up to two 30-minute builds with an additional gross recovery allowance of US$0.50 within the total US$5-equivalent envelope. The 30-minute build compute exposure at the Iowa default-worker list rate is US$0.18 each. The prior 22.447-second failure remains recorded separately.

## Container correction

Inspected the pinned Linux amd64 base and its original signed APT source configuration. Both Debian and Debian Security source comments encode the November 23, 2026 snapshot. The container now uses those exact archives, including Bookworm main, updates and security. On the exact base digest, a local APT simulation resolved all 63 required packages, with zero upgrades, removals or downgrades. The `perl` and installed `perl-base` candidates both resolved to `5.36.0-7+deb12u4`. No essential downgrade override was applied. Original Python dependency locks, CUDA 12.8 torch wheel, and upstream SmolWAM revision were retained for the first recovery build.

## IAP and OS Login

The active principal's authenticated project permission test returned `iap.tunnelInstances.accessViaIAP`, `compute.instances.osLogin`, `compute.instances.osAdminLogin` and `compute.projects.get`. The current Owner role already supplies the tunnel permission. The rejected additional IAP binding is unnecessary. The earlier worker service account `actAs` test also passed.

The organization membership restriction rejected this principal as outside the permitted organization. The organization permission test returned no `compute.oslogin.updateExternalUser`. OS Login profile lookup returned no POSIX account or registered SSH key. This is the remaining SSH blocker. Use a permitted organization member as the operator and verify their OS Login identity and approved public key before connecting. If retaining the external operator, an organization administrator must establish an approved external-user OS Login path. No roles, organizational policies, keys or firewall rules were changed. No instance exists to test a live tunnel. [IAP TCP forwarding](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding) · [OS Login required roles](https://docs.cloud.google.com/compute/docs/oslogin/set-up-oslogin)

## Recovery builds

The first recovery build `7f0f5b5f-90d2-4416-95ca-772be07ec397` at `3fc896b` passed APT and installed the hashed runtime lock and LIBERO. It failed after 462.038 seconds at SmolWAM metadata generation. The runtime lock pins `packaging==24.1`, while the build backend requires `packaging>=24.2` for the upstream SPDX license expression. Computed gross compute was US$0.046204.

Validated a targeted separation using the exact base image and pinned upstream checkout with network disabled. Its preinstalled `packaging==26.4`, `setuptools==79.0.1` and `wheel==0.46.3` built the SmolWAM wheel successfully. The Dockerfile now builds the wheel before installing the runtime lock and installs the built wheel with `--no-deps`. No dependency lock, CUDA version, source revision or model code changed.

The second recovery build `176a4939-5951-4883-bb22-61a1c4054ab8` at `2828605` succeeded in **662.492 seconds** (11 min 02.492 s). All three Cloud Build steps passed. The hashed runtime packages, LIBERO 0.1.1 and SmolWAM 1.0.0 installed. The scoped dependency check reported only the five predeclared unused LIBERO extras. A network-disabled container imported Torch 2.7.1+cu128, MuJoCo 3.3.2, robosuite 1.4.0, imageio and SmolWAM, and loaded the ten-task LIBERO Spatial suite. CUDA 12.8 wheel metadata and Linux amd64 were confirmed. These CPU-side checks did not exercise a GPU, EGL rendering, a full episode or model loading.

Artifact Registry separately confirmed the same immutable digest returned by Cloud Build. The image is **4,655,604,509 bytes** in the registry (4.34 GiB) and **8,924,725,092 bytes** by Docker image inspect (8.31 GiB).

```text
us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/smolwam@sha256:d8b5b908bd28d7edb3d31fd1a8124d38fc733118a97fe9146b70bcd7cf96f225
```

Computed gross worker cost **US$0.11245** for the two recovery attempts (US$0.04620 and US$0.06625), or **US$0.11470** including the original failed build. At US$0.10/GiB-month, a month of image retention is approximately US$0.43 and 21 days approximately US$0.30, before allowances. Even counting all 21 days toward recovery, the combined estimate is about US$0.42 including a small operation/log allowance. Reconcile retention before day 21 and obtain approval for any deletion. Planned one-month registry cost exceeds the earlier US$0.40 provision by about US$0.03, and the complete revised P1 estimate remains below US$5. No promotional offset assumed. Invoice amounts remain unverified. [Cloud Build pricing](https://cloud.google.com/build/pricing) · [Artifact Registry pricing](https://cloud.google.com/artifact-registry/pricing)

Logs, APT and offline packaging evidence, exact request bodies, build measurements, registry metadata and SSH permission results are in `/Volumes/LaCie/Research/predictive-state-learning/analysis/2026-12-13-build-recovery/`, with a verified SHA-256 manifest. Recovery stopped after success. No infrastructure was recreated and no VM was provisioned. The remaining P1 gates are the OS Login identity, separate owner authorization for GPU provisioning, and live GPU/EGL and independent artifact restoration checks.
