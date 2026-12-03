import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';

export const dynamic = 'force-dynamic';

export function GET() {
  return NextResponse.json(getPluginAvailability(), {
    headers: { 'Cache-Control': 'no-store' },
  });
}
