import { API_BASE_URL } from "./apiConfig";

import type {
  DocumentSummary,
  DocumentUploadResponse,
} from "../types/document";

function getErrorMessage(data: unknown, fallback: string): string {
  if (
    typeof data === "object" &&
    data !== null &&
    "detail" in data &&
    typeof data.detail === "string"
  ) {
    return data.detail;
  }

  return fallback;
}

export async function getDocuments(): Promise<DocumentSummary[]> {
  const response = await fetch(`${API_BASE_URL}/api/documents/`);

  const data: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    throw new Error(
      getErrorMessage(data, "Unable to load documents.")
    );
  }

  if (!Array.isArray(data)) {
    throw new Error("The server returned an invalid document list.");
  }

  return data as DocumentSummary[];
}

export function uploadDocument(
  file: File,
  onProgress: (progress: number) => void
): Promise<DocumentUploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();

    formData.append("file", file);

    xhr.open("POST", `${API_BASE_URL}/api/documents/upload`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        const progress = Math.round(
          (event.loaded / event.total) * 100
        );

        onProgress(progress);
      }
    };

    xhr.onload = () => {
      let data: unknown;

      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        data = null;
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        if (
          typeof data !== "object" ||
          data === null ||
          !("document_id" in data)
        ) {
          reject(new Error("The server returned an invalid upload response."));
          return;
        }

        resolve(data as DocumentUploadResponse);
        return;
      }

      reject(
        new Error(
          getErrorMessage(data, "Document upload failed.")
        )
      );
    };

    xhr.onerror = () => {
      reject(new Error("Unable to connect to the backend server."));
    };

    xhr.onabort = () => {
      reject(new Error("Document upload was cancelled."));
    };

    xhr.send(formData);
  });
}