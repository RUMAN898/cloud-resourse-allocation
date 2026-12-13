"""
PERSON 2 - Allocation algorithms: baselines, Genetic Algorithm (GA), Memetic Algorithm (MA)
-------------------------------------------------------------------------------------------
What is inside:
  - Stopped ................. exception raised when the user presses Stop
  - round_robin, greedy ..... the baseline allocations
  - tournament .............. selection
  - crossover ............... one-point crossover
  - mutate .................. random VM change
  - local_search ............ hill climbing (the "memetic" part)
  - evolve .................. the main loop: memetic=False -> GA, memetic=True -> MA

Key ideas to understand:
  1. GA: population -> selection -> crossover -> mutation -> elitism, repeated for `gens` generations.
  2. MA = GA + local search: after each generation the best `ls_top` individuals are improved
     by hill climbing (move one task to another VM, keep the move only if fitness improves).
  3. Elitism keeps the best individuals unchanged, so the best fitness never gets worse.
  4. Baselines: round robin (task i -> VM i mod n) and greedy (VM that finishes the task first).

Uses: nothing from the project (only random and numpy).     Used by: problem.py, gui_control.py
"""
import random
import numpy as np
 
 
# ================================ Baselines ==================================
 
def round_robin(p):
    return [t % p.n_vms for t in range(p.n_tasks)]
 
def greedy(p):
    busy = np.zeros(p.n_vms)
    sol = []
    for t in range(p.n_tasks):
        execution_times = p.lengths[t] / p.speeds
        finish_times = busy + execution_times
 
        vm = np.argmin(finish_times)
 
        busy[vm] = finish_times[vm]
        sol.append(int(vm))
    return sol
 
# ============================== GA / MA engine ===============================
class Stopped(Exception):
    pass
 
 
def tournament(pop, fits, k):
    selected = random.sample(list(enumerate(fits)), k)
 
    winner = min(selected, key=lambda x: x[1])
 
    return pop[winner[0]][:]
 
 
def crossover(a, b, rate):
    if random.random() <= rate:
        point = random.randint(1, len(a) - 1)
 
        child1 = a[:point] + b[point:]
        child2 = b[:point] + a[point:]
 
        return child1, child2
 
    return a[:], b[:]
 
 
def mutate(s, rate, n_vms):
    for i in range(len(s)):
        if random.random() < rate:
            s[i] = random.randrange(n_vms)
    return s
 
 
def local_search(p, sol, steps):
    """Hill climbing: move a random task to a random VM, keep only improvements."""
    best, best_fit = sol[:], p.fitness(sol)
    for _ in range(steps):
        cand = best[:]
        cand[random.randrange(p.n_tasks)] = random.randrange(p.n_vms)
        f = p.fitness(cand)
        if f < best_fit:
            best, best_fit = cand, f
    return best
 
 
 
def evolve(p, cfg, memetic, stop_event):
 
    population = []
    for _ in range(cfg["pop"]):
        population.append(p.random_solution())
 
    history = []
    best_solution = None
    best_fitness = float("inf")
 
    for generation in range(cfg["gens"]):
 
        if stop_event.is_set():
            raise Stopped()
 
        fitness_values = []
        for solution in population:
            fitness_values.append(p.fitness(solution))
 
        sorted_indices = np.argsort(fitness_values)
 
        current_best = sorted_indices[0]
 
        if fitness_values[current_best] < best_fitness:
            best_fitness = fitness_values[current_best]
            best_solution = population[current_best][:]
 
        history.append(best_fitness)
 
        next_population = []
 
        for index in sorted_indices[:cfg["elite"]]:
            next_population.append(population[index][:])
 
        while len(next_population) < cfg["pop"]:
 
            parent1 = tournament(population, fitness_values, cfg["k"])
            parent2 = tournament(population, fitness_values, cfg["k"])
 
            child1, child2 = crossover(parent1, parent2, cfg["cx"])
 
            child1 = mutate(child1, cfg["mut"], p.n_vms)
            next_population.append(child1)
 
            if len(next_population) < cfg["pop"]:
                child2 = mutate(child2, cfg["mut"], p.n_vms)
                next_population.append(child2)
 
        if memetic:
 
            next_population.sort(key=p.fitness)
 
            selected_count = min(cfg["ls_top"], len(next_population))
 
            for index in range(selected_count):
                improved_solution = local_search(
                    p,
                    next_population[index],
                    cfg["ls_steps"]
                )
 
                next_population[index] = improved_solution
 
        population = next_population
 
    final_fitness = [p.fitness(s) for s in population]
 
    best_index = int(np.argmin(final_fitness))
 
    if final_fitness[best_index] < best_fitness:
        best_fitness = final_fitness[best_index]
        best_solution = population[best_index][:]
 
    history.append(best_fitness)
 
    return best_solution, history