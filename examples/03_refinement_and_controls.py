import lfm

plan = lfm.RefinementPlan(
    axis="spacing",
    values=(0.4, 0.2, 0.1),
    expected_order_minimum=1.9,
    maximum_finest_residual=0.011,
)
report = lfm.run_refinement(
    plan,
    build=lambda spacing: spacing,
    evaluate=lambda spacing: spacing**2,
    residual=float,
    applicable=lambda _residual: True,
    matched=lambda residual: residual <= 0.2,
)
print(report)
print(lfm.run_builtin_red_team())
