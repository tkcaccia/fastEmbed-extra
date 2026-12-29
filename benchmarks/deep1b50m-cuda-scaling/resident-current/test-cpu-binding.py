"""CPU affinity checks. These tests require neither GPU nor root access."""
import unittest
from cpu_binding import choose


class Binding(unittest.TestCase):
    def test_two_devices_near_one_socket(self):
        txt = ("GPU0 X PIX 48-95,144-191 1 N/A\n"
               "GPU1 PIX X 48-95,144-191 1 N/A\n")
        siblings = {i:i%96 for i in range(192)}
        plan = choose(txt, 2, set(siblings), siblings)
        self.assertEqual(plan["cpus"], list(range(48,56)))
        self.assertEqual(plan["chosen_local_per_gpu"], [8,8])
        plan = choose(txt, 2, set(range(12)), siblings)
        self.assertEqual(plan["cpus"], list(range(8)))
        self.assertEqual(plan["chosen_local_per_gpu"], [0,0])

    def test_split_and_no_siblings(self):
        topo = "GPU0 X SYS 0-7 0 N/A\nGPU1 SYS X 8-15 1 N/A\n"
        siblings = {i:i//2 for i in range(16)}
        plan = choose(topo, 2, set(siblings), siblings)
        self.assertEqual(plan["chosen_local_per_gpu"], [4,4])
        self.assertEqual(plan["cpus"], list(range(0,16,2)))
        with self.assertRaises(RuntimeError):
            choose(topo, 2, set(range(14)), siblings)

    def test_plain_and_formatted_headers(self):
        siblings = {i: i % 96 for i in range(192)}
        for cards in (1, 2, 4, 8):
            tags = ["GPU" + str(i) for i in range(cards)]
            header = " ".join(tags) + " CPU Affinity NUMA Affinity GPU NUMA ID"
            body = ""
            for i, tag in enumerate(tags):
                links = ["X" if i == j else "PIX" for j in range(cards)]
                body += " ".join([tag] + links + ["48-95,144-191", "1", "N/A"]) + "\n"
            for title in (header, "\x1b[4m" + header + "\x1b[0m"):
                text = "\t" + title + "\n" + body + "\nLegend:\n  X = Self\n"
                plan = choose(text, cards, set(siblings), siblings)
                self.assertEqual(plan["cpus"], list(range(48, 56)))
                self.assertEqual(plan["chosen_local_per_gpu"], [8] * cards)

    def test_non_gpu_columns(self):
        text = ("GPU0 NIC0 CPU Affinity NUMA Affinity GPU NUMA ID\n"
                "GPU0 X NODE 8-15 1 N/A\n"
                "NIC0 NODE X\n")
        siblings = {i: i for i in range(16)}
        self.assertEqual(choose(text, 1, set(siblings), siblings)["cpus"],
                         list(range(8, 16)))

    def test_malformed_matrix(self):
        siblings = {i: i for i in range(16)}
        for text in ("GPU0 GPU1 CPU Affinity", "GPU0 X 0-3",
                     "GPU0 PIX X 8-15\nGPU1 X PIX 8-15",
                     "GPU0 X PIX 8-15\nGPU0 PIX X 8-15",
                     "GPU0 X PIX 8-15\nGPU1 PIX X 15-8",
                     "GPU0 X X 8-15\nGPU1 PIX X 8-15"):
            with self.assertRaises(ValueError):
                choose(text, 2, set(siblings), siblings)

    def test_missing_topology_and_partial_local(self):
        siblings = {i:i for i in range(12)}
        for topo, expected in (("GPU0 X N/A N/A N/A", list(range(8))),
                               ("GPU0 X 10-11 0 N/A", [0,1,2,3,4,5,10,11])):
            self.assertEqual(choose(topo,1,set(siblings),siblings)["cpus"], expected)


if __name__ == "__main__":
    unittest.main()
