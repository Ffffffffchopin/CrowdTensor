# Provider Boundary

CrowdTensor treats compute providers as external resource owners. The active
package records generic capability information and schedules bounded work; it
does not acquire accounts, automate cloud quotas, bypass provider policies, or
embed credentials.

Workers connect outbound to a user-owned session. A hosted notebook or
temporary runtime is represented as an intermittent Compute Island, not as a
stable rank in a collective group. The session controller fences stale work,
reclaims expired leases, and preserves checkpoint lineage.

Provider-specific launchers can be added as optional adapters. They must keep
credentials and side effects outside `crowdtensor/core`, expose explicit user
approval, and include a bounded CPU/protocol test before being advertised.
