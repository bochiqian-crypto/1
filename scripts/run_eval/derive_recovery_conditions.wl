(* derive_recovery_conditions.wl
   Formal recovery-condition derivation for candidate-gated tracking.
   Run with:
     wolframscript -file scripts/run_eval/derive_recovery_conditions.wl
*)

ClearAll["Global`*"];

(* --------------------------------------------------------------- *)
(* 1) Symbols and assumptions                                      *)
(* --------------------------------------------------------------- *)
$Assumptions =
  g > 0 && d > 0 && q > 0 && r > 0 &&
  wda > 0 && ws > 0 &&
  0 <= sT <= 1 && 0 <= sF <= 1 &&
  sigma > 0 && H >= 1;

sigma = Sqrt[q + r];

(* --------------------------------------------------------------- *)
(* 2) Gate-hit probability of true candidate under lock offset d   *)
(*    Delta ~ Normal[d, sigma^2], hit if |Delta| <= g              *)
(* --------------------------------------------------------------- *)
pHit = CDF[NormalDistribution[d, sigma], g] - CDF[NormalDistribution[d, sigma], -g];
pRecoverInH = 1 - (1 - pHit)^H;

(* Useful inverse design: solve minimal g for target recovery prob *)
targetPR = Symbol["targetPR"];
gSolve = Solve[
   pRecoverInH >= targetPR && 0 < targetPR < 1,
   g,
   Reals
   ];

(* --------------------------------------------------------------- *)
(* 3) One-step score-vs-distance decision inequality               *)
(*    choose true if:                                               *)
(*    wda*|dT| - ws*sT <= wda*|dF| - ws*sF                          *)
(*    -> ws*(sT - sF) >= wda*(|dT|-|dF|)                            *)
(* --------------------------------------------------------------- *)
dT = Symbol["dT"];
dF = Symbol["dF"];
scoreIneq = ws*(sT - sF) >= wda*(Abs[dT] - Abs[dF]);

(* Solve ws lower-bound when sT > sF *)
wsBound = FullSimplify[
   Solve[scoreIneq && sT > sF, ws, Reals],
   Assumptions -> $Assumptions && dT >= 0 && dF >= 0
   ];

(* --------------------------------------------------------------- *)
(* 4) Strict-lock case approximation                               *)
(*    False mode near prediction => dF ~ 0, true is far => dT ~ d  *)
(*    Then ws*(sT-sF) >= wda*d                                      *)
(* --------------------------------------------------------------- *)
lockIneq = ws*(sT - sF) >= wda*d;
lockWsBound = FullSimplify[
   Solve[lockIneq && sT > sF, ws, Reals],
   Assumptions -> $Assumptions
   ];

(* --------------------------------------------------------------- *)
(* 5) Numeric evaluation for current project defaults              *)
(* --------------------------------------------------------------- *)
params = <|
   "d_deg" -> 70.0,
   "q_deg" -> 8.0,
   "r_deg" -> 20.0,
   "H" -> 10,
   "targetPR" -> 0.95
   |>;

(* Convert to radians where needed *)
dVal = params["d_deg"]*Degree;
qVal = params["q_deg"]*Degree;
rVal = params["r_deg"]*Degree;
hVal = params["H"];
tVal = params["targetPR"];

pHitFn[g_] := N[pHit /. {d -> dVal, q -> qVal^2, r -> rVal^2, H -> hVal, sigma -> Sqrt[qVal^2 + rVal^2]}];
pRecFn[g_] := N[pRecoverInH /. {d -> dVal, q -> qVal^2, r -> rVal^2, H -> hVal, sigma -> Sqrt[qVal^2 + rVal^2]}];

gStar = FindRoot[pRecFn[g] == tVal, {g, 40 Degree}][[1, 2]];

(* Example threshold for score weight under lock case *)
wsReq = FullSimplify[
   (wda*d)/(sT - sF),
   Assumptions -> $Assumptions && sT > sF
   ];

(* --------------------------------------------------------------- *)
(* 6) Print results                                                 *)
(* --------------------------------------------------------------- *)
Print["=== Recovery Derivation ==="];
Print["pHit(g,d,q,r) = ", pHit // TraditionalForm];
Print["pRecoverInH = ", pRecoverInH // TraditionalForm];
Print["Gate solve template (for targetPR): ", gSolve // TraditionalForm];
Print["General ws bound: ", wsBound // TraditionalForm];
Print["Lock-case ws bound: ", lockWsBound // TraditionalForm];

Print["\n=== Numeric Example (project-like defaults) ==="];
Print["d = ", params["d_deg"], " deg"];
Print["q_std = ", params["q_deg"], " deg, r_std = ", params["r_deg"], " deg"];
Print["H = ", hVal, ", targetPR = ", tVal];
Print["Required gate g* ≈ ", N[gStar/Degree, 4], " deg to reach targetPR in H frames"];
Print["At g=35 deg, pRecoverInH ≈ ", N[pRecFn[35 Degree], 5]];
Print["At g=45 deg, pRecoverInH ≈ ", N[pRecFn[45 Degree], 5]];
Print["At g=55 deg, pRecoverInH ≈ ", N[pRecFn[55 Degree], 5]];

