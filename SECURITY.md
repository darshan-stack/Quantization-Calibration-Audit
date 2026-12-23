# Security notes

## Temporary exception: CVE-2026-137940 (Pillow)

**Status:** temporarily suppressed in the CI vulnerability scan; the underlying
Pillow release is not patched by this exception.

The GitHub-reviewed advisory
[GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
lists Pillow versions through 13.0.0 as affected and currently lists no patched
package release. The upstream code fix was merged in
[python-pillow/Pillow#10641](https://github.com/python-pillow/Pillow/pull/10641),
but a merged source change is not the same as a published, installable release.

The issue concerns signed 32-bit overflow in the ImageMath integer divide
and modulo operators for the INT32_MIN / -1 and INT32_MIN % -1 cases. The
current QCA code uses Pillow for image opening, conversion, resizing and
fixture generation. It does not import or call PIL.ImageMath or execute the
affected arithmetic operators in its image pipeline.

For that reason, CI temporarily runs pip-audit with an ignore entry for this
single CVE. All other vulnerabilities reported by pip-audit continue to fail
the security job. This exception does not assert that the dependency is safe
in every downstream use or that the package vulnerability has been fixed.

**Removal condition:** when Pillow publishes a release that includes the
upstream fix, update the Pillow lower bound and lock/requirements files, verify
the image pipeline and tests against that release, then remove the
--ignore-vuln CVE-2026-137940 argument and this note.
