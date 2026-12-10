# Security policy

## Supported version

Only the latest 3.x release is supported.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Email the
maintainer with the affected version, a minimal reproduction, and the likely
impact, and allow reasonable time for a fix before disclosure.

The package has no network service, authentication layer, checkpoint loader,
or arbitrary-code deserializer. Its optional CuPy dependency executes the same
array formulas as NumPy on a local device.
