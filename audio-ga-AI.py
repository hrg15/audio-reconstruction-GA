import time
import librosa
import numpy as np
import soundfile as sf
import sounddevice as sd
import matplotlib.pyplot as plt

TARGET_FILE = 'target.wav'
SAMPLE_RATE = 8000
POPULATION_SIZE = 85
MUTATION_RATE = 0.1
MUTATION_STRENGTH = 0.2
TOTAL_GENERATIONS = 2000


def audio_to_feature():
    audio, sr = librosa.load(TARGET_FILE, sr=SAMPLE_RATE)
    print(audio[:100])
    print(f'Sample Rate: {sr}')
    D = librosa.stft(audio)
    magnitude = np.abs(D)           # [1, 10, 100, 1000] , remove the phase
    print(f'Spectrogram shape: {magnitude[:100]}')
    features = np.log1p(magnitude)  # [0.69, 2.39, 4.61, 6.91]
    print(f'Spectrogram shape: {features[:100]}')
    print(f'Spectrogram shape: {features.shape}')
    print(f'Spectrogram size: {features.size}')
    return features



def feature_to_audio(features, filename="reconstructed.wav"):
    s = np.expm1(features)
    reconstructed = librosa.griffinlim(s)
    sf.write(filename, reconstructed, SAMPLE_RATE)
    return reconstructed


def play_audio(audio):
    sd.play(audio, SAMPLE_RATE)
    sd.wait()


def plot_convergence(best_fitness_history):
    plt.figure(figsize=(10, 5))
    plt.plot(best_fitness_history)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("Fitness Convergence")
    plt.grid(True)
    plt.savefig("convergence.png")
    plt.show()


def create_population(pop_size, shape):
    population = []
    for i in range(pop_size):
        chromosome = np.random.uniform(low=0, high=1, size=shape)
        population.append(chromosome)
    
    population = np.array(population)
    print(f'Population shape: {population.shape}')
    print(f'Population size: {population.size}')
    print(f'Population: {population[:20]}')
    return population


def tournament_selection(population, fitness_scores, tournament_size=3):
    pop_size = population.shape[0]
    selected_indices = np.random.choice(pop_size, size=tournament_size, replace=False)
    best_index = selected_indices[np.argmin(fitness_scores[selected_indices])]
    return population[best_index]

def column_crossover(parent1, parent2):
    num_frames = parent1.shape[1]
    mask = np.random.rand(num_frames) < 0.5
    child = np.where(mask, parent1, parent2)
    return child
 

def mutate(chromosome, mutation_rate, mutation_strength):
    mutated = chromosome.copy()
    mutation_mask = np.random.rand(*chromosome.shape) < mutation_rate
    noise = np.random.normal(loc=0.0, scale=mutation_strength, size=chromosome.shape)
    mutated[mutation_mask] += noise[mutation_mask]
    mutated = np.clip(mutated, 0, None)
    return mutated


def fitness(chromosome, target):
    mse = np.mean((chromosome - target) ** 2)
    numerator = np.linalg.norm(chromosome - target, ord='fro')
    denominator = np.linalg.norm(target, ord='fro') + 1e-10   
    spectral_convergence = numerator / denominator
    total_fitness = mse + spectral_convergence
    return total_fitness

def genetic_algorithm(target_spectrogram, population, elitism_count=2, early_stop_threshold=1e-5, early_stop_patience=200):
 
    target_shape = target_spectrogram.shape

    best_fitness_history = [] 
    best_overall = None
    best_overall_fitness = np.inf

    no_improvement_counter = 0
    start_time = time.time()

    for generation in range(TOTAL_GENERATIONS):

        fitness_scores = np.array([
            fitness(individual, target_spectrogram)
            for individual in population
        ])

        best_index = np.argmin(fitness_scores)
        best_fitness_this_gen = fitness_scores[best_index]
        best_individual_this_gen = population[best_index]

        best_fitness_history.append(best_fitness_this_gen)

        if best_fitness_this_gen < best_overall_fitness:
            improvement = best_overall_fitness - best_fitness_this_gen
            best_overall_fitness = best_fitness_this_gen
            best_overall = best_individual_this_gen.copy()

            if improvement < early_stop_threshold:
                no_improvement_counter += 1
            else:
                no_improvement_counter = 0
        else:
            no_improvement_counter += 1

        if generation % 100 == 0:
            elapsed = time.time() - start_time
            print(f"Generation {generation} | Best fitness: {best_fitness_this_gen:.6f} | Elapsed: {elapsed:.1f}s")

        if generation % 2000 == 0 and generation > 0:
            print(f"--- Checkpoint at generation {generation}:")
            checkpoint_audio = feature_to_audio(best_overall, f"reconstructed_gen{generation}.wav")
            play_audio(checkpoint_audio)

        if no_improvement_counter >= early_stop_patience:
            print(f"Early stopping in the {generation} generation. ")
            break

        new_population = []

        elite_indices = np.argsort(fitness_scores)[:elitism_count]
        for idx in elite_indices:
            new_population.append(population[idx].copy())

        while len(new_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population, fitness_scores)
            parent2 = tournament_selection(population, fitness_scores)

            child = column_crossover(parent1, parent2)
            child = mutate(child, MUTATION_RATE, MUTATION_STRENGTH)

            new_population.append(child)

        population = np.array(new_population)

    total_time = time.time() - start_time
    print(f"\n Finish in: {total_time:.1f} seconds")
    print(f" The best fitness: {best_overall_fitness:.6f}")

    return best_overall, best_fitness_history

def main():
    features = audio_to_feature()
    population = create_population(POPULATION_SIZE, features.shape)
    best_overall, best_fitness_history = genetic_algorithm(features, population)
    final_audio = feature_to_audio(best_overall, "reconstructed_final.wav")
    play_audio(final_audio)
    plot_convergence(best_fitness_history)


if __name__ == "__main__":
    main()

