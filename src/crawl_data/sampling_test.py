NUM_SAMPLES = 50
import unittest
from web_sampling import SamplingFrom, sample_data, save_data

class TestWebSampling(unittest.TestCase):
    def test_common_crawl(self):
        """Test sampling from Common Crawl."""
        samples = sample_data(SamplingFrom.COMMON_CRAWL, NUM_SAMPLES)
        save_data(samples, "outputs/common_crawl_samples.json")
        self.assertEqual(len(samples), NUM_SAMPLES, f"Should retrieve exactly {NUM_SAMPLES} samples from Common Crawl")

    def test_c4(self):
        """Test sampling from C4."""
        samples = sample_data(SamplingFrom.C4, NUM_SAMPLES)
        save_data(samples, "outputs/c4_samples.json")
        self.assertEqual(len(samples), NUM_SAMPLES, f"Should retrieve exactly {NUM_SAMPLES} samples from C4")

    def test_fineweb(self):
        """Test sampling from FineWeb."""
        samples = sample_data(SamplingFrom.FINEWEB, NUM_SAMPLES)
        save_data(samples, "outputs/fineweb_samples.json")
        self.assertEqual(len(samples), NUM_SAMPLES, f"Should retrieve exactly {NUM_SAMPLES} samples from FineWeb")

if __name__ == '__main__':
    unittest.main()
