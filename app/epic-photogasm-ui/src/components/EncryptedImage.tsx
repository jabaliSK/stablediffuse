import { useEffect, useState } from 'react';
import { Lock } from 'lucide-react';
import { resolveEncryptedImageUrl } from '../services/vault';

interface EncryptedImageProps {
  src: string;
  alt?: string;
  className?: string;
  loading?: 'lazy' | 'eager';
  onResolvedUrl?: (resolved: string) => void;
}

export default function EncryptedImage({
  src,
  alt = '',
  className = '',
  loading,
  onResolvedUrl,
}: EncryptedImageProps) {
  const [resolvedSrc, setResolvedSrc] = useState<string | null>(
    src && !src.endsWith('.enc') ? src : null
  );
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setFailed(false);

    if (!src) {
      setResolvedSrc(null);
      return;
    }

    if (!src.endsWith('.enc')) {
      setResolvedSrc(src);
      onResolvedUrl?.(src);
      return;
    }

    resolveEncryptedImageUrl(src)
      .then((blobUrl) => {
        if (!cancelled) {
          setResolvedSrc(blobUrl);
          onResolvedUrl?.(blobUrl);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setResolvedSrc(null);
          setFailed(true);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [src, onResolvedUrl]);

  if (failed) {
    return (
      <div className={`flex flex-col items-center justify-center bg-zinc-900 text-amber-400/80 ${className}`}>
        <Lock className="w-5 h-5 mb-1" />
        <span className="text-[10px] font-medium">Locked</span>
      </div>
    );
  }

  if (!resolvedSrc) {
    return <div className={`bg-zinc-900 animate-pulse ${className}`} />;
  }

  return <img src={resolvedSrc} alt={alt} className={className} loading={loading} />;
}
