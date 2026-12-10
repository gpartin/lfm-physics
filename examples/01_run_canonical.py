import lfm

wave = lfm.maxwell_light_wave(16, mode_number=4)
simulation = lfm.Simulation(lfm.SimulationConfig(grid_size=wave.shape, dt=wave.dt, backend="cpu"))
simulation.load_pattern(wave)
result = simulation.run(
    20,
    observers={
        "maxwell": lfm.maxwell_observer(),
        "health": lfm.health_observer(),
        "charges": lfm.phase_charge_observer(),
    },
    sample_every=5,
    sample_initial=True,
)
print(result.samples[-1])
