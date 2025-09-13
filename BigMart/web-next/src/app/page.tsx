import ApiSettings from "@/components/ApiSettings";
import CsvPredictor from "@/components/CsvPredictor";
import JsonPredictor from "@/components/JsonPredictor";

export default function Page() {
  return (
    <>
      <h1>🛒 Big Mart Sales Forecasting</h1>
      <p className="muted">Configure your API URL, then upload a CSV or send JSON rows to get predictions from the trained model.</p>
      <ApiSettings />
      <CsvPredictor />
      <JsonPredictor />
    </>
  );
}
