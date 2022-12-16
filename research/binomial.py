from scipy.stats import binom

if __name__ == '__main__':
    x = 1 - binom.cdf(1, 100, 0.3)

    print(x)