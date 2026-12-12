import unittest

from clinical_predcal_cli.tripod import (
    ITEMS,
    SECTION_ORDER,
    SECTION_TITLES,
    checklist,
    checklist_markdown,
    parse_sections,
    select_items,
)


class ItemStructureTests(unittest.TestCase):
    def test_item_count(self):
        self.assertEqual(len(ITEMS), 27)

    def test_numbering_is_sequential(self):
        self.assertEqual([item.number for item in ITEMS], list(range(1, 28)))

    def test_unique_numbers(self):
        self.assertEqual(len({item.number for item in ITEMS}), 27)

    def test_sections_are_known(self):
        for item in ITEMS:
            self.assertIn(item.section, SECTION_ORDER)

    def test_topics_not_empty(self):
        for item in ITEMS:
            self.assertTrue(item.topic.strip())
            self.assertGreater(len(item.prompt), 40)

    def test_applies_to_valid(self):
        for item in ITEMS:
            self.assertTrue(set(item.applies_to) <= {"development", "validation"})
            self.assertTrue(item.applies_to)

    def test_every_section_present(self):
        self.assertEqual({item.section for item in ITEMS}, set(SECTION_ORDER))

    def test_all_sections_have_titles(self):
        self.assertEqual(set(SECTION_TITLES), set(SECTION_ORDER))


class FilterTests(unittest.TestCase):
    def test_select_all(self):
        items = select_items(list(SECTION_ORDER), "both")
        self.assertEqual(len(items), 27)

    def test_methods_only(self):
        items = select_items(["methods"], "both")
        self.assertEqual(len(items), 14)
        self.assertTrue(all(item.section == "methods" for item in items))

    def test_results_only(self):
        self.assertEqual(len(select_items(["results"], "both")), 6)

    def test_development_filter(self):
        items = select_items(list(SECTION_ORDER), "development")
        topics = {item.topic for item in items}
        self.assertNotIn("External validation", topics)
        self.assertNotIn("Model updating", topics)

    def test_validation_filter(self):
        items = select_items(list(SECTION_ORDER), "validation")
        topics = {item.topic for item in items}
        self.assertNotIn("Model development", topics)
        self.assertNotIn("Internal validation", topics)

    def test_development_and_validation_differ(self):
        development = select_items(list(SECTION_ORDER), "development")
        validation = select_items(list(SECTION_ORDER), "validation")
        self.assertEqual(len(development), 24)
        self.assertEqual(len(validation), 24)
        self.assertNotEqual(
            {item.number for item in development},
            {item.number for item in validation},
        )

    def test_invalid_study_type(self):
        with self.assertRaises(ValueError):
            select_items(list(SECTION_ORDER), "unknown")

    def test_parse_sections_order(self):
        self.assertEqual(parse_sections("results,title"), ["title", "results"])

    def test_parse_sections_invalid(self):
        with self.assertRaises(ValueError):
            parse_sections("methods,nope")

    def test_parse_sections_default(self):
        self.assertEqual(parse_sections(None), SECTION_ORDER)


class ExportTests(unittest.TestCase):
    def test_json_shape(self):
        payload = checklist()
        self.assertEqual(payload["items_count"], 27)
        self.assertEqual(len(payload["items"]), 27)
        item = payload["items"][0]
        for key in ("number", "section", "topic", "item", "applies_to", "reported"):
            self.assertIn(key, item)

    def test_json_filtered(self):
        payload = checklist("development", "methods")
        self.assertLess(payload["items_count"], 27)
        self.assertTrue(all(item["section"] == "methods" for item in payload["items"]))

    def test_markdown_sections(self):
        text = checklist_markdown()
        for title in SECTION_TITLES.values():
            self.assertIn(f"## {title}", text)

    def test_markdown_checkboxes(self):
        text = checklist_markdown()
        self.assertEqual(text.count("- [ ]"), 27)

    def test_markdown_citation(self):
        self.assertIn("BMJ 2024", checklist_markdown())

    def test_markdown_filtered(self):
        text = checklist_markdown("both", "title")
        self.assertEqual(text.count("- [ ]"), 1)


if __name__ == "__main__":
    unittest.main()
