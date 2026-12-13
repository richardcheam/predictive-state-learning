# P1 Storage certificate trust validation

The `a4d776f` review authorised targeted validation of the pinned SDK runtime after the P1 bootstrap stopped on a certificate verification error. The earlier Debian CPU probe covered the worker's Storage permissions and release contract.

## Local reproduction

Ran the exact pinned Cloud SDK image as Linux amd64 locally. The bundled interpreter is Python 3.14.10 with OpenSSL 3.5.10. OpenSSL reported `/etc/ssl/cert.pem` as its default certificate file, which did not exist. Its initial context loaded zero CA certificates and a Storage HTTPS request reproduced the certificate verification error. Setting `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` loaded 148 CAs from the SDK image and produced an HTTP response from Storage over verified HTTPS. Both hostname checking and `CERT_REQUIRED` were asserted.

The startup script sets this environment variable for the pinned supervisor and both bootstrap log transfers. The supervisor passes it to the exact-object transfer subprocesses and uses it when polling the independent release. The provider launch command and startup both reject missing or malformed digests and generation-qualified references before the bootstrap proceeds.

The private CPU probe uses the pinned COS image, pinned Cloud SDK and bundled Python, the existing worker identity and subnet, and the same startup, transfer, release and publication paths. Synthetic preflight frames and one synthetic episode replace accelerator-dependent callbacks. The probe has a separate run namespace and shorter reserves. P1 retains its original reserves, case selection and execution path.

## Production-equivalent CPU result

The single private COS `e2-micro` probe passed. The worker downloaded both exact input generations over certificate-validated HTTPS. The live supervisor published the planned, preflight, episode-start, episode and final bundles with receipts. The operator independently recovered preflight generation `1797160127633150` and published its create-only release. The worker consumed it, completed the synthetic episode and published the final bundle and bootstrap log. Restored bundle hashes and video decode passed. The VM was deleted and the independent instance, disk, address and snapshot inventories were empty.

The revised gross P1 reserve is US$3.32 before tax and currency conversion, with zero promotional offset. It includes the original US$3.09 reserve, US$0.147 for the two prior L4 allocations and US$0.07 for all three CPU probe allowances, rounded upward. Richard authorised up to six additional capacity-only Iowa GPU requests after this gate. Archive evidence is on LaCie under `runs/psl-cos-probe-20261213`.
