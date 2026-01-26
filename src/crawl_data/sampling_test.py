NUM_SAMPLES = 10000
MIN_LEN : int = 200
MAX_LEN : int = 40000
MAX_RETRY : int = 3 # try to extract three times the data in NUM_SAMPLES, and quit anyway if results not full yet

import unittest
from web_sampling import SamplingFrom, sample_data, save_data

class TestWebSampling(unittest.TestCase):
    def test_common_crawl(self):
        """Test sampling from Common Crawl."""
        samples = sample_data(sampling_from=SamplingFrom.COMMON_CRAWL,
                              num_samples=NUM_SAMPLES,
                              min_val=MIN_LEN,
                              max_val=MAX_LEN,
                              max_retry=MAX_RETRY)
        save_data(samples, "outputs/common_crawl_samples.json")
        self.assertEqual(len(samples), NUM_SAMPLES, f"Should retrieve exactly {NUM_SAMPLES} samples from Common Crawl")
        min_val = min([len(val['text']) for val in samples])
        max_val = max([len(val['text']) for val in samples])
        self.assertTrue(min_val >= MIN_LEN and max_val <= MAX_LEN)

    def test_c4(self):
        """Test sampling from C4."""
        samples = sample_data(sampling_from=SamplingFrom.C4,
                              num_samples=NUM_SAMPLES,
                              min_val=MIN_LEN,
                              max_val=MAX_LEN,
                              max_retry=MAX_RETRY)
        save_data(samples, "outputs/c4_samples.json")
        self.assertEqual(len(samples), NUM_SAMPLES, f"Should retrieve exactly {NUM_SAMPLES} samples from C4")
        min_val = min([len(val['text']) for val in samples])
        max_val = max([len(val['text']) for val in samples])
        self.assertTrue(min_val >= MIN_LEN and max_val <= MAX_LEN)

    def test_fineweb(self):
        """Test sampling from FineWeb."""
        samples = sample_data(sampling_from=SamplingFrom.FINEWEB,
                              num_samples=NUM_SAMPLES,
                              min_val=MIN_LEN,
                              max_val=MAX_LEN,
                              max_retry=MAX_RETRY)
        save_data(samples, "outputs/fineweb_samples.json")
        self.assertEqual(len(samples), NUM_SAMPLES, f"Should retrieve exactly {NUM_SAMPLES} samples from FineWeb")
        min_val = min([len(val['text']) for val in samples])
        max_val = max([len(val['text']) for val in samples])
        self.assertTrue(min_val >= MIN_LEN and max_val <= MAX_LEN)

if __name__ == '__main__':
    unittest.main()
