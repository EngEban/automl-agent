"""Shared SSRF destination predicate for outbound requests.

One predicate for every caller that connects to a user-supplied
destination (dataset URL import, provider endpoints): the address
must be globally routable *and* outside the explicit deny ranges
below. ``ipaddress``'s ``is_global`` alone is not sufficient -- it
reports some special-use ranges as global (site-local ``fec0::/10``,
the well-known NAT64 prefix ``64:ff9b::/96`` whose embedded IPv4 can
be a metadata address, and multicast), and it reports others as
non-global only via the private flag (CGNAT ``100.64.0.0/10`` is
neither ``is_private`` nor ``is_reserved``). Explicit denies keep
the guarantee independent of stdlib registry-table quirks.

IPv4-mapped IPv6 addresses are unwrapped first, so
``::ffff:100.64.0.1`` is judged as the CGNAT address it reaches.
6to4/Teredo/NAT64 embeddings are denied as ranges rather than
unwrapped: the embedded IPv4 is attacker-chosen, so no embedded
value makes the destination safe to pin.
"""
from __future__ import annotations

import ipaddress

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# Cloud metadata endpoints, denied even where they look global
# (Azure's platform virtual IP is a public-looking address).
METADATA_IPS = frozenset({
    ipaddress.ip_address("169.254.169.254"),  # EC2/GCP/Azure IMDS
    ipaddress.ip_address("168.63.129.16"),    # Azure platform VIP
    ipaddress.ip_address("fd00:ec2::254"),    # AWS IPv6 IMDS
})

_DENIED_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("100.64.0.0/10"),      # CGNAT shared address space
    ipaddress.ip_network("fec0::/10"),          # deprecated site-local
    ipaddress.ip_network("64:ff9b::/96"),       # NAT64 well-known prefix
    ipaddress.ip_network("64:ff9b:1::/48"),     # NAT64 local-use prefix
)


def unwrap_mapped(address: IPAddress) -> IPAddress:
    """Return the IPv4 form of an IPv4-mapped IPv6 address."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def is_metadata_ip(address: IPAddress) -> bool:
    return unwrap_mapped(address) in METADATA_IPS


def is_public_ip(address: IPAddress) -> bool:
    """True only for a globally routable, non-special-use address."""
    normalized = unwrap_mapped(address)
    if normalized in METADATA_IPS:
        return False
    for network in _DENIED_NETWORKS:
        if normalized.version == network.version and normalized in network:
            return False
    if not normalized.is_global:
        return False
    # Belt-and-braces against registry-table quirks (e.g. multicast
    # reports is_global=True): a public unicast destination is none
    # of these.
    return not (
        normalized.is_loopback
        or normalized.is_private
        or normalized.is_link_local
        or normalized.is_multicast
        or normalized.is_reserved
        or normalized.is_unspecified
        or getattr(normalized, "is_site_local", False)
    )
