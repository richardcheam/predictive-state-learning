# P2 preparation from P1 artifacts

This is a review of one closed smoke run. It records observations and candidate explanations for future testing. No new episode was run.

## Independent artifact review

Decoded each saved MP4 and reviewed contact sheets across all 12 rollouts. Each 20 fps video has one two-camera frame for each executed policy action. All action vectors contained seven finite components, action counts matched the episode records, and recorded latencies matched the number of model calls. The bowl-placement video visibly shows the bowl moved onto the plate.

In Spatial task 0 the panel rows are wrist then primary. The columns are current observation, decoded forecast and actual observation. The observer saved the pre-action observation at query 1 and the actual observation after 16 environment steps. The first video frame is post-action 1. Comparing the right panel against the first 32 decoded video frames, after matching camera order and resolution, gave its closest match at one-based frame 16. The match is approximate because the saved MP4 is compressed and the panel uses JPEG preprocessing. The video lacks the exact pre-action frame. This verifies endpoint alignment and does not score forecast accuracy. The middle column shows blurred object and arm detail.

## LIBERO-10 task 3

The robot approaches the black bowl, lifts it and moves it toward the extended lower drawer. The wrist view shows the bowl near the drawer opening, then loses a clear view of the bowl and drawer interior. The primary view shows the arm remaining near the cabinet and small subsequent movements without visually unambiguous completion. The evaluator reached 520 policy actions and 33 model calls, recording a step-limit failure on the combined goal. The last gripper-command sign change was action 170 (one-based). The final 350 commands kept that sign while other action components continued to vary. The gripper command is recorded control input. It does not measure physical contact or gripper aperture.

The archived views do not establish whether the bowl satisfied its placement predicate or whether closing the drawer was the only unmet condition. Plausible explanations include inaccurate placement, unsuccessful drawer closure or a failure to recover after either event. The clips and command vectors cannot distinguish these explanations or establish a representation failure. The one aligned panel is from a different task. P2 could start by defining how to observe the two task predicates separately and checking what state signals the simulator already exposes. Execution and any held-out evaluation remain separate owner decisions.

## Pinned predicate definitions

The hash-verified LIBERO 0.1.1 source package (SHA-256 `31f17f69ced68e2ecde630353dda924372b0b7b647991e21eade231b241fc373`) declares two goal terms in `bddl_files/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.bddl`. The initial drawer predicate is `Open white_cabinet_1_bottom_region`. The goal requires both of these terms on the same state:

- **Placement:** `In akita_black_bowl_1 white_cabinet_1_bottom_region`. The site contact check always returns true. The substantive criterion is whether the bowl body's origin falls strictly within the site's approximated bounds. `SiteObject.in_box` uses the site position and `abs(site_xmat @ size)` as world-axis half-extents, extending the lower z bound by 0.01 m. This checks a point rather than full bowl geometry or physical support.
- **Closure:** `Close white_cabinet_1_bottom_region`. The site state looks up its parent body's joints and requires that each pass `WhiteCabinet.is_close`. The pinned `white_cabinet.xml` places `bottom_region` on the body with slide joint `bottom_level`. The runtime joint is namespaced. Resolve it through the site definition and MuJoCo address API. The predicate tests `qpos > 0.0`, a strict threshold derived from the lower endpoint of the configured close range.

The read-only observation point for a future approved run is immediately after each original `env.step` returns. Read both terms from the unwrapped kitchen tabletop environment (`envs/problems/libero_kitchen_tabletop_manipulation.py`)'s `parsed_problem["goal_state"]` and call its existing `_eval_predicate(term)` independently for each term. Record both booleans, drawer qpos, bowl body origin and drawer site transform with the executed-action index. The conjunction should equal the existing success predicate at that state. This preserves the existing reward, termination and controller, while distinguishing entry, loss of containment and closure. P1 did not save those simulator state signals, so the two predicate traces cannot be recovered from the video and commands.
